"""
Local CPU Latency Benchmark for CivicRoute Vision Pipeline.

Measures both:
1. Pure ONNX Runtime CPU inference latency (Session.run).
2. Full end-to-end core.vision_engine.classify_defect_image() latency
   (EXIF transpose + 640x640 letterbox + ONNX inference + output decoding).
3. Optional PyTorch CPU baseline comparison if --pt-model is supplied and
   ultralytics is installed in the current environment.
"""

from __future__ import annotations

import argparse
import io
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from core.vision_engine import (
    DEFAULT_MODEL_PATH,
    INPUT_SIZE,
    classify_defect_image,
    preprocess_image,
)


def _summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(np.min(arr)), 2),
    }


def _load_or_make_image_bytes(image_path: Path | None) -> tuple[bytes, Image.Image]:
    if image_path is not None:
        raw = image_path.read_bytes()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return raw, img

    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    img = Image.fromarray(pixels, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue(), img


def benchmark_onnx_cpu(
    model_path: Path,
    image_path: Path | None,
    *,
    warmup: int = 5,
    runs: int = 50,
    pt_model_path: Path | None = None,
) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"ONNX model not found at {model_path}. "
            "Export yolo26n_civic.onnx from Colab (training/train_and_eval_colab.py) "
            "and place it in models/yolo26n_civic.onnx first."
        )

    raw_bytes, rgb_img = _load_or_make_image_bytes(image_path)
    tensor, _ = preprocess_image(rgb_img, target_size=INPUT_SIZE)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name

    # Warmup
    for _ in range(warmup):
        session.run(None, {input_name: tensor})
        classify_defect_image(raw_bytes, model_path=model_path)

    raw_times: list[float] = []
    e2e_times: list[float] = []

    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: tensor})
        raw_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        classify_defect_image(raw_bytes, model_path=model_path)
        e2e_times.append((time.perf_counter() - t1) * 1000.0)

    raw_stats = _summarize_ms(raw_times)
    e2e_stats = _summarize_ms(e2e_times)

    print("\n=== CivicRoute Local CPU Latency Benchmark ===")
    print(f"Host CPU       : {platform.processor() or platform.machine()}")
    print(f"ONNX Artifact  : {model_path} ({model_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Runs           : {runs} (after {warmup} warmup runs)")
    print(f"ONNX Raw Run   : mean={raw_stats['mean_ms']} ms | p50={raw_stats['p50_ms']} ms | p95={raw_stats['p95_ms']} ms")
    print(f"End-to-End CPU : mean={e2e_stats['mean_ms']} ms | p50={e2e_stats['p50_ms']} ms | p95={e2e_stats['p95_ms']} ms")
    target_ok = e2e_stats["mean_ms"] < 100.0
    print(f"< 100ms Target : {'PASS' if target_ok else 'EXCEEDS TARGET'}")

    if pt_model_path is not None and pt_model_path.is_file():
        try:
            from ultralytics import YOLO
        except ImportError:
            print("[INFO] ultralytics not installed in this lightweight venv; skipping PyTorch CPU comparison.")
            return

        pt_model = YOLO(str(pt_model_path))
        for _ in range(warmup):
            pt_model.predict(source=rgb_img, imgsz=INPUT_SIZE, device="cpu", rect=False, nms=False, verbose=False)

        pt_times: list[float] = []
        for _ in range(runs):
            tp = time.perf_counter()
            pt_model.predict(source=rgb_img, imgsz=INPUT_SIZE, device="cpu", rect=False, nms=False, verbose=False)
            pt_times.append((time.perf_counter() - tp) * 1000.0)
        pt_stats = _summarize_ms(pt_times)
        speedup = round(pt_stats["mean_ms"] / max(0.01, raw_stats["mean_ms"]), 2)
        print(f"PyTorch CPU    : mean={pt_stats['mean_ms']} ms | p50={pt_stats['p50_ms']} ms | p95={pt_stats['p95_ms']} ms")
        print(f"ONNX Speedup   : {speedup}x faster than PyTorch CPU")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CivicRoute ONNX Runtime CPU latency.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to yolo26n_civic.onnx")
    parser.add_argument("--image", type=Path, default=None, help="Optional real defect photo for benchmarking")
    parser.add_argument("--pt-model", type=Path, default=None, help="Optional .pt checkpoint for PyTorch CPU comparison")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    benchmark_onnx_cpu(
        model_path=args.model,
        image_path=args.image,
        warmup=args.warmup,
        runs=args.runs,
        pt_model_path=args.pt_model,
    )


if __name__ == "__main__":
    main()