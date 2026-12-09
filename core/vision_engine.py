"""
CPU Vision Inference Engine for CivicRoute.

Runs fine-tuned Ultralytics YOLO26n (models/yolo26n_civic.onnx) on CPU via
ONNX Runtime with strict input validation, bounded concurrency, and explicit
degradation (MODEL_UNAVAILABLE) if model weights are missing or fail.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional, Union

import numpy as np
import onnxruntime as ort
from PIL import Image

from core.image_safety import ImageValidationError, open_validated_image

CLASS_NAMES: tuple[str, ...] = (
    "pothole",
    "garbage_pile",
    "street_light",
    "open_drain_manhole",
)

DEFAULT_CONFIDENCE_THRESHOLD = 0.60
INPUT_SIZE = 640
PAD_VALUE = 114
MIN_DETECTION_FLOOR = 0.15

MAX_CONCURRENT_INFERENCES = int(os.getenv("CIVICROUTE_MAX_CONCURRENT_INFERENCES", "2"))
INFERENCE_ACQUIRE_TIMEOUT_SEC = float(os.getenv("CIVICROUTE_INFERENCE_QUEUE_TIMEOUT_SEC", "5.0"))

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "yolo26n_civic.onnx"
)

_SESSION_CACHE: dict[Path, ort.InferenceSession] = {}
_SESSION_LOCK = threading.Lock()
_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(max(1, MAX_CONCURRENT_INFERENCES))


@dataclass(frozen=True)
class LetterboxMeta:
    """Stores scaling and padding offsets needed to un-project boxes to original pixels."""

    orig_width: int
    orig_height: int
    scale: float
    pad_x: int
    pad_y: int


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

    status: str  # "CONFIDENT" | "NEEDS_CONFIRMATION" | "MODEL_UNAVAILABLE" | "READ_ERROR"
    engine_mode: str  # "onnx" | "stub" | "unavailable"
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


def preprocess_image(
    rgb_img: Image.Image, target_size: int = INPUT_SIZE
) -> tuple[np.ndarray, LetterboxMeta]:
    """
    Letterbox-resize an RGB PIL image to (target_size, target_size) and normalize
    to NCHW float32 tensor in [0.0, 1.0].
    """
    orig_w, orig_h = rgb_img.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid image dimensions: {orig_w}x{orig_h}")

    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))

    resized = rgb_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (target_size, target_size), (PAD_VALUE, PAD_VALUE, PAD_VALUE))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    nchw = np.ascontiguousarray(np.expand_dims(chw, axis=0))

    meta = LetterboxMeta(
        orig_width=orig_w,
        orig_height=orig_h,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    return nchw, meta


def _unletterbox_xyxy(
    x1: float, y1: float, x2: float, y2: float, meta: LetterboxMeta
) -> tuple[int, int, int, int]:
    """Project 640x640 letterboxed box coordinates back to original image pixels."""
    ox1 = (x1 - meta.pad_x) / meta.scale
    oy1 = (y1 - meta.pad_y) / meta.scale
    ox2 = (x2 - meta.pad_x) / meta.scale
    oy2 = (y2 - meta.pad_y) / meta.scale

    return (
        int(round(max(0.0, min(float(meta.orig_width), ox1)))),
        int(round(max(0.0, min(float(meta.orig_height), oy1)))),
        int(round(max(0.0, min(float(meta.orig_width), ox2)))),
        int(round(max(0.0, min(float(meta.orig_height), oy2)))),
    )


def decode_yolo_output(
    raw_output: np.ndarray,
    meta: LetterboxMeta,
    min_score: float = MIN_DETECTION_FLOOR,
) -> list[DetectionBox]:
    """
    Decode YOLO26n ONNX output tensor into sorted DetectionBox objects.
    """
    out = np.asarray(raw_output, dtype=np.float32)
    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]

    boxes: list[DetectionBox] = []

    if out.ndim == 2 and out.shape[1] == 6:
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
    elif out.ndim == 2 and out.shape[0] == 4 + len(CLASS_NAMES):
        preds = out.T
        cls_scores = preds[:, 4:]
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


def _get_onnx_session(model_path: Path) -> ort.InferenceSession:
    """Lazily initialize and cache a CPU-only ONNX Runtime session."""
    resolved = model_path.resolve()
    with _SESSION_LOCK:
        session = _SESSION_CACHE.get(resolved)
        if session is not None:
            return session

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
        opts.inter_op_num_threads = 1

        session = ort.InferenceSession(
            str(resolved),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        _SESSION_CACHE[resolved] = session
        return session


def check_vision_readiness(model_path: Union[Path, str] = DEFAULT_MODEL_PATH) -> tuple[bool, str]:
    """Readiness check verifying the production ONNX model is present and loads cleanly."""
    resolved = Path(model_path)
    if not resolved.is_file():
        return False, f"Production ONNX model not found at {resolved}."
    try:
        session = _get_onnx_session(resolved)
        inp_shape = session.get_inputs()[0].shape
        out_shape = session.get_outputs()[0].shape
        return True, f"ONNX ready ({resolved.name}: {inp_shape} -> {out_shape})."
    except Exception as exc:
        return False, f"ONNX model failed readiness check: {type(exc).__name__}: {exc}"


def _run_stub_inference(
    rgb_img: Image.Image,
    stub_class: Optional[str] = None,
    stub_confidence: Optional[float] = None,
) -> list[DetectionBox]:
    """Explicit unit-test-only stub predictor (never auto-invoked in production)."""
    w, h = rgb_img.size
    if stub_class is not None:
        if stub_class not in CLASS_NAMES:
            return []
        cls_id = CLASS_NAMES.index(stub_class)
        conf = float(stub_confidence) if stub_confidence is not None else 0.86
    else:
        thumb = rgb_img.resize((32, 32), Image.Resampling.BILINEAR).tobytes()
        digest = hashlib.sha256(thumb).digest()
        cls_id = digest[0] % len(CLASS_NAMES)
        conf = (
            float(stub_confidence)
            if stub_confidence is not None
            else round(0.74 + (digest[1] / 255.0) * 0.19, 4)
        )

    if conf < MIN_DETECTION_FLOOR:
        return []

    return [
        DetectionBox(
            class_id=cls_id,
            class_name=CLASS_NAMES[cls_id],
            confidence=round(conf, 4),
            bbox_xyxy=(int(w * 0.18), int(h * 0.22), int(w * 0.82), int(h * 0.80)),
        )
    ]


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
    Validate and classify a civic defect photograph on CPU, applying the 0.60 gate.
    Never silently fabricates predictions if the ONNX model is missing or fails.
    """
    threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else load_confidence_threshold()
    )

    try:
        rgb_img = open_validated_image(source, decode_rgb=True)
    except ImageValidationError as exc:
        return VisionPredictionResult(
            status="READ_ERROR",
            engine_mode="unavailable",
            needs_manual_confirmation=True,
            message=str(exc),
        )

    orig_size = rgb_img.size

    if force_stub:
        t0 = time.perf_counter()
        _, _ = preprocess_image(rgb_img, target_size=INPUT_SIZE)
        detections = _run_stub_inference(
            rgb_img, stub_class=stub_class, stub_confidence=stub_confidence
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        engine_mode = "stub"
    else:
        resolved_model = Path(model_path)
        if not resolved_model.is_file():
            return VisionPredictionResult(
                status="MODEL_UNAVAILABLE",
                engine_mode="unavailable",
                needs_manual_confirmation=True,
                image_size=orig_size,
                message=(
                    "Automated vision model is currently unavailable in this deployment. "
                    "Please select the civic defect category manually below."
                ),
            )

        acquired = _INFERENCE_SEMAPHORE.acquire(timeout=INFERENCE_ACQUIRE_TIMEOUT_SEC)
        if not acquired:
            return VisionPredictionResult(
                status="MODEL_UNAVAILABLE",
                engine_mode="unavailable",
                needs_manual_confirmation=True,
                image_size=orig_size,
                message=(
                    "Vision classifier is temporarily busy with concurrent requests. "
                    "Please select the defect category manually or retry shortly."
                ),
            )

        try:
            t0 = time.perf_counter()
            tensor, meta = preprocess_image(rgb_img, target_size=INPUT_SIZE)
            session = _get_onnx_session(resolved_model)
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: tensor})
            detections = decode_yolo_output(outputs[0], meta)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            engine_mode = "onnx"
        except Exception as exc:
            return VisionPredictionResult(
                status="MODEL_UNAVAILABLE",
                engine_mode="unavailable",
                needs_manual_confirmation=True,
                image_size=orig_size,
                message=(
                    f"Automated image classification encountered an error ({type(exc).__name__}). "
                    "Please select the civic defect category manually below."
                ),
            )
        finally:
            _INFERENCE_SEMAPHORE.release()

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