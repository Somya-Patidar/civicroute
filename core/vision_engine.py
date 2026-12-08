"""
CPU Vision Inference Engine for CivicRoute.

Supports two seamless execution modes behind one deterministic interface:
1. ONNX Mode: Runs fine-tuned Ultralytics YOLO26n (yolo26n_civic.onnx) via
   ONNX Runtime CPUExecutionProvider (<100ms target latency).
2. Stub Mode: Deterministic fallback when yolo26n_civic.onnx is not yet present,
   enabling end-to-end testing of the 0.60 confidence gate and routing pipeline.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

from altair import value
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

CLASS_NAMES: tuple[str, ...] = (
    "pothole",
    "garbage_pile",
    "street_light",
    "open_drain_manhole",
)

# 0.15 is the initial detection floor. Predictions below it are discarded.
# Predictions between 0.15 and 0.60 can be shown but require manual confirmation.
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
INPUT_SIZE = 640
PAD_VALUE = 114 # Padding value for letterboxing
MIN_DETECTION_FLOOR = 0.15

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "yolo26n_civic.onnx"
)

# Thread-safe cache of initialized ONNX Runtime sessions keyed by resolved path
_SESSION_CACHE: dict[Path, ort.InferenceSession] = {}
_SESSION_LOCK = threading.Lock()

# This class stores information about how the original image was resized and padded.
# The model will predict bounding boxes in the 640 × 640 coordinate system. But CivicRoute needs those boxes in the original image's coordinate system.
# To convert them back, the code needs to remember:
@dataclass(frozen=True)
class LetterboxMeta:
    """Stores scaling and padding offsets needed to un-project boxes to original pixels."""

    orig_width: int
    orig_height: int
    scale: float
    pad_x: int
    pad_y: int

# This represents one detected object.
@dataclass(frozen=True)
class DetectionBox:
    """Single detected civic defect bounding box in original image coordinates."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class VisionPredictionResult:
    """Structured output emitted by the vision engine."""

    status: str  # "CONFIDENT" | "NEEDS_CONFIRMATION" | "READ_ERROR"
    engine_mode: str  # "onnx" | "stub"
    predicted_class: Optional[str] = None
    confidence: float = 0.0
    needs_manual_confirmation: bool = True
    detections: tuple[DetectionBox, ...] = ()
    inference_ms: float = 0.0
    image_size: Optional[tuple[int, int]] = None
    message: str = ""


def load_confidence_threshold() -> float:
    """Read confidence_threshold from config/taxonomy.json with safe 0.60 fallback."""
    taxonomy_path = Path(__file__).resolve().parent.parent / "config" / "taxonomy.json"
    try:
        with taxonomy_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        val = float(data.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        return val if 0.0 < val < 1.0 else DEFAULT_CONFIDENCE_THRESHOLD
    except (OSError, ValueError, TypeError):
        return DEFAULT_CONFIDENCE_THRESHOLD

# When a photo is captured, the camera or smartphone often stores orientation information in its EXIF metadata.
# EXIF metadata tells Pillow how the image should be oriented, and ImageOps.exif_transpose() automatically applies that correction.
def _open_rgb_image(source: Union[bytes, bytearray, Path, str, BinaryIO]) -> Image.Image:
    """Open image stream, apply EXIF orientation transpose, and convert to RGB."""
    stream: Any = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with Image.open(stream) as img:
        transposed = ImageOps.exif_transpose(img)
        return transposed.convert("RGB")

# It accepts:- A PIL RGB image, A target size, defaulting to 640.
# It returns:- A NumPy tensor and The LetterboxMeta object needed to reverse the resizing later.
def preprocess_image( rgb_img: Image.Image, target_size: int = INPUT_SIZE
) -> tuple[np.ndarray, LetterboxMeta]:
    """
    Letterbox-resize an RGB PIL image to (target_size, target_size) and normalize
    to NCHW float32 tensor in [0.0, 1.0].
    """
    orig_w, orig_h = rgb_img.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid image dimensions: {orig_w}x{orig_h}")
    
    # We want to fit the image inside a 640 × 640 square without changing its aspect ratio.
    #eg: (1920,1080) -> (640, 360) with padding on top and bottom
    scale = min(target_size / orig_w, target_size / orig_h)
    # or: scale = max(orig_w / 640, orig_h / 640)
    #     scale = 1 / scale

    # The dimensions are multiplied by the scale factor.
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))

# BILINEAR is an image-resampling method.

# When resizing an image, the new pixels may not map exactly to old pixels. Bilinear interpolation estimates the new pixel values based on nearby pixels.
    resized = rgb_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # This creates a 640 × 640 RGB image filled with the padding color(114,114,114).
    canvas = Image.new("RGB", (target_size, target_size), (PAD_VALUE, PAD_VALUE, PAD_VALUE))
    pad_x = (target_size - new_w) // 2      #eg: (640 - 640) // 2 = 0
    pad_y = (target_size - new_h) // 2          # (640 - 360) // 2 = 140 at top and bottom
    canvas.paste(resized, (pad_x, pad_y))

    # The model expects normalized floating-point values from 0 to 1.
    arr = np.asarray(canvas, dtype=np.float32) / 255.0  # (H, W, Channel): (640, 640, 3)
    chw = np.transpose(arr, (2, 0, 1))  # (C, H, W):Many ONNX YOLO exports expect channels first.
# Machine-learning models commonly process batches of images, 1 means one image is being processed.
    nchw = np.ascontiguousarray(np.expand_dims(chw, axis=0))  # (1, C, H, W)

    meta = LetterboxMeta(
        orig_width=orig_w,
        orig_height=orig_h,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    return nchw, meta

# Preprocessing changed the image size and added padding.
# Now the model will return bounding boxes relative to the 640 × 640 image. But those coordinates need to be converted back to the original image.
def _unletterbox_xyxy(
    x1: float, y1: float, x2: float, y2: float, meta: LetterboxMeta
) -> tuple[int, int, int, int]:
    """Project 640x640 letterboxed box coordinates back to original image pixels."""
    ox1 = (x1 - meta.pad_x) / meta.scale
    oy1 = (y1 - meta.pad_y) / meta.scale
    ox2 = (x2 - meta.pad_x) / meta.scale
    oy2 = (y2 - meta.pad_y) / meta.scale

# This prevents the returned bounding box from going outside the original image boundaries.
    clamped_x1 = int(round(max(0.0, min(float(meta.orig_width), ox1))))
    clamped_y1 = int(round(max(0.0, min(float(meta.orig_height), oy1))))
    clamped_x2 = int(round(max(0.0, min(float(meta.orig_width), ox2))))
    clamped_y2 = int(round(max(0.0, min(float(meta.orig_height), oy2))))
    return (clamped_x1, clamped_y1, clamped_x2, clamped_y2)

# The YOLO model doesn't directly return a DetectionBox object. It returns numerical arrays.
# The decoder converts those arrays into meaningful CivicRoute detections (structured output).
def decode_yolo_output(
    raw_output: np.ndarray,
    meta: LetterboxMeta,
    min_score: float = MIN_DETECTION_FLOOR,
) -> list[DetectionBox]:
    """
    Decode YOLO26n ONNX output tensor into sorted DetectionBox objects.

    Supports:
    - Native NMS-free end2end output: (1, 300, 6) or (300, 6) -> [x1, y1, x2, y2, score, cls_id]
    - Fallback raw head output: (1, 4 + num_classes, N) -> [cx, cy, w, h, cls_scores...]
    """
    out = np.asarray(raw_output, dtype=np.float32)
    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]    #If the output has a batch dimension of 1, this removes it.

    boxes: list[DetectionBox] = []

# This branch expects each row to contain six values: [x1, y1, x2, y2, score, class_id]
    if out.ndim == 2 and out.shape[1] == 6:
        # Native YOLO26 end2end NMS-free rows: [x1, y1, x2, y2, score, class_id]
        valid_rows = out[out[:, 4] >= min_score]
        for row in valid_rows:
            score = float(row[4])
            cls_id = int(round(float(row[5])))
            if not (0 <= cls_id < len(CLASS_NAMES)):
                continue
            xyxy = _unletterbox_xyxy(
                float(row[0]), float(row[1]), float(row[2]), float(row[3]), meta
            )
            boxes.append(
                DetectionBox(
                    class_id=cls_id,
                    class_name=CLASS_NAMES[cls_id],
                    confidence=round(score, 4),
                    bbox_xyxy=xyxy,
                )
            )
# Raw YOLO output shape: (8, N)
# 8 = 4 bounding-box values (cx, cy, w, h) + 4 class scores
# N = number of candidate detections (possible object regions predicted by YOLO)
    elif out.ndim == 2 and out.shape[0] == 4 + len(CLASS_NAMES):
        preds = out.T  # Transpose (8, N) -> (N, 8), so each row represents one candidate
        cls_scores = preds[:, 4:]   
        #[cx, cy, w, h, garbage_score, pothole_score, damaged_road_score, waterlogging_score]

        # argmax() returns the index of the maximum value, not the maximum value itself.
        #axis=1 means we want the index of the maximum value along each row (for each prediction).
        cls_ids = np.argmax(cls_scores, axis=1)
        best_scores = cls_scores[np.arange(len(preds)), cls_ids]
        keep = best_scores >= min_score
        for row, cls_id, score in zip(preds[keep], cls_ids[keep], best_scores[keep]):
            cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            xyxy = _unletterbox_xyxy(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0, meta)
            cid = int(cls_id)
            boxes.append(
                DetectionBox(
                    class_id=cid,
                    class_name=CLASS_NAMES[cid],
                    confidence=round(float(score), 4),
                    bbox_xyxy=xyxy,
                )
            )
    else:
        raise ValueError(f"Unsupported YOLO ONNX output tensor shape: {raw_output.shape}")

    boxes.sort(key=lambda b: b.confidence, reverse=True)
    return boxes

# You generally don't want to establish a completely new database connection for every query. Similarly, you don't want to initialize your model session for every uploaded image.
def _get_onnx_session(model_path: Path) -> ort.InferenceSession:    
    #returns an ONNX Runtime session.
    """Lazily initialize and cache a CPU-only ONNX Runtime session."""
    resolved = model_path.resolve()
    with _SESSION_LOCK:
        session = _SESSION_CACHE.get(resolved)  #cache lookup
        if session is not None:
            return session
# This creates a configuration object that controls how ONNX Runtime initializes & executes model.
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        #controls how many CPU threads be used to parallelize an individual operator's computation
        # use up to 4 threads for intra-operator parallelism.
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1) 
        opts.inter_op_num_threads = 1

        session = ort.InferenceSession(
            str(resolved),      #Location of the ONNX model
            sess_options=opts,  #Runtime optimization and threading configuration
            providers=["CPUExecutionProvider"],     #Forces execution using CPU.
        )
        _SESSION_CACHE[resolved] = session
        return session


def _run_stub_inference(
    rgb_img: Image.Image,
    stub_class: Optional[str] = None,
    stub_confidence: Optional[float] = None,
) -> list[DetectionBox]:
    """
    Deterministic stub predictor used prior to Step 8 ONNX model export.
    Hashes a 32x32 image fingerprint so repeated uploads yield consistent results.
    """
    w, h = rgb_img.size
    if stub_class is not None:
        # If the supplied class does not exist in CLASS_NAMES, the function returns an empty list.
        if stub_class not in CLASS_NAMES:
            return []
        cls_id = CLASS_NAMES.index(stub_class)
        conf = float(stub_confidence) if stub_confidence is not None else 0.86
    else:        
# Because hashing the entire original image is unnecessary for this testing mechanism.A small image fingerprint is sufficient.
        thumb = rgb_img.resize((32, 32), Image.Resampling.BILINEAR).tobytes()
        digest = hashlib.sha256(thumb).digest()
        cls_id = digest[0] % len(CLASS_NAMES)
        # Default stub confidence in [0.74, 0.93] unless explicitly overridden
        conf = (
            float(stub_confidence)
            if stub_confidence is not None
            else round(0.74 + (digest[1] / 255.0) * 0.19, 4)
        )

    if conf < MIN_DETECTION_FLOOR:
        return []

    box = DetectionBox(
        class_id=cls_id,
        class_name=CLASS_NAMES[cls_id],
        confidence=round(conf, 4),
        bbox_xyxy=(int(w * 0.18), int(h * 0.22), int(w * 0.82), int(h * 0.80)),
    )
    return [box]


def classify_defect_image(
    source: Union[bytes, bytearray, Path, str, BinaryIO],
    *,
    model_path: Union[Path, str] = DEFAULT_MODEL_PATH,
    confidence_threshold: Optional[float] = None,
    force_stub: bool = False,
    stub_class: Optional[str] = None,
    stub_confidence: Optional[float] = None,
) -> VisionPredictionResult:
    """
    Classify a civic defect photograph on CPU and apply the 0.60 confidence gate.

    Args:
        source: Uploaded image bytes, stream, or path.
        model_path: Path to exported yolo26n_civic.onnx artifact.
        confidence_threshold: Minimum score for automatic routing (default 0.60).
        force_stub: Force stub inference even if an ONNX file exists.
        stub_class: Optional explicit class override when running in stub mode.
        stub_confidence: Optional explicit confidence override when running in stub mode.
    """
    threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else load_confidence_threshold()
    )

    try:
        rgb_img = _open_rgb_image(source)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return VisionPredictionResult(
            status="READ_ERROR",
            engine_mode="stub",
            needs_manual_confirmation=True,
            message=f"Could not decode image for classification: {exc}",
        )

    orig_size = rgb_img.size
    resolved_model = Path(model_path)
    use_onnx = (not force_stub) and resolved_model.is_file()

    t0 = time.perf_counter()
    if use_onnx:
        engine_mode = "onnx"
        tensor, meta = preprocess_image(rgb_img, target_size=INPUT_SIZE)
        session = _get_onnx_session(resolved_model)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: tensor})
        detections = decode_yolo_output(outputs[0], meta)
    else:
        engine_mode = "stub"
        # Still exercise preprocessing to validate image geometry consistently
        _, _ = preprocess_image(rgb_img, target_size=INPUT_SIZE)
        detections = _run_stub_inference(
            rgb_img, stub_class=stub_class, stub_confidence=stub_confidence
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not detections:
        return VisionPredictionResult(
            status="NEEDS_CONFIRMATION",
            engine_mode=engine_mode,
            predicted_class=None,
            confidence=0.0,
            needs_manual_confirmation=True,
            detections=(),
            inference_ms=latency_ms,
            image_size=orig_size,
            message="No supported civic defect detected above noise floor. Please select category manually.",
        )

    top = detections[0]
    if top.confidence < threshold:
        return VisionPredictionResult(
            status="NEEDS_CONFIRMATION",
            engine_mode=engine_mode,
            predicted_class=top.class_name,
            confidence=top.confidence,
            needs_manual_confirmation=True,
            detections=tuple(detections),
            inference_ms=latency_ms,
            image_size=orig_size,
            message=(
                f"Low confidence ({top.confidence:.0%} < {threshold:.0%}) for '{top.class_name}'. "
                "Manual confirmation required before portal mapping."
            ),
        )

    return VisionPredictionResult(
        status="CONFIDENT",
        engine_mode=engine_mode,
        predicted_class=top.class_name,
        confidence=top.confidence,
        needs_manual_confirmation=False,
        detections=tuple(detections),
        inference_ms=latency_ms,
        image_size=orig_size,
        message=f"Detected '{top.class_name}' with {top.confidence:.0%} confidence.",
    )