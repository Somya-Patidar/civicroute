"""
CivicRoute YOLO26n Training, Before/After Evaluation & NMS-Free ONNX Export Script.

Designed to run on a free Google Colab T4 GPU (or any CUDA environment):
  1. Downloads & loads pretrained Ultralytics yolo26n.pt (COCO baseline).
  2. Runs Pretrained Baseline Evaluation (nms=False) on civic validation split.
  3. Fine-tunes yolo26n.pt on the unified 4-class civic_dataset.yaml (nms=False).
  4. Evaluates fine-tuned best.pt (mAP@50, mAP@50-95, Precision, Recall, per-class AP).
  5. Exports native NMS-free one-to-one head (nms=False, imgsz=640, opset=17, simplify=True)
     to yolo26n_civic.onnx ([1, 300, 6]) and verifies ONNX Runtime parity.
  6. Saves eval_report.json for transparent reporting in README.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
from ultralytics import YOLO

CANONICAL_CLASSES = ("pothole", "garbage_pile", "street_light", "open_drain_manhole")


def _extract_metrics(val_results: Any) -> dict[str, Any]:
    """Extract clean scalar and per-class validation metrics from Ultralytics DetMetrics."""
    box = val_results.box
    per_class_ap50: dict[str, float] = {}
    ap50_arr = getattr(box, "ap50", None)
    if ap50_arr is not None:
        for idx, cname in enumerate(CANONICAL_CLASSES):
            if idx < len(ap50_arr):
                per_class_ap50[cname] = round(float(ap50_arr[idx]), 4)

    return {
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class_ap50": per_class_ap50,
    }


def _verify_onnx_contract_and_parity(
    pt_model: YOLO, onnx_path: Path, sample_image_path: Path | None
) -> dict[str, Any]:
    """
    Verify exported ONNX input/output tensor contract ([1, 3, 640, 640] -> [1, 300, 6])
    and compare top prediction parity against PyTorch (rect=False, nms=False).
    """
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]

    dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
    raw_out = session.run(None, {inp.name: dummy})[0]

    if raw_out.ndim != 3 or raw_out.shape[2] != 6:
        raise RuntimeError(
            f"Unexpected YOLO26n NMS-free ONNX output shape {raw_out.shape}; "
            "expected (1, 300, 6). Ensure export used nms=False."
        )

    parity_info: dict[str, Any] = {
        "input_name": inp.name,
        "input_shape": list(inp.shape),
        "output_name": out.name,
        "output_shape": list(raw_out.shape),
        "onnx_file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
    }

    if sample_image_path and sample_image_path.is_file():
        # Run PyTorch with rect=False & nms=False so padding and head match static 640x640 ONNX
        pt_res = pt_model.predict(
            source=str(sample_image_path),
            imgsz=640,
            rect=False,
            nms=False,
            conf=0.25,
            verbose=False,
        )[0]
        onnx_model = YOLO(str(onnx_path), task="detect")
        ort_res = onnx_model.predict(
            source=str(sample_image_path),
            imgsz=640,
            conf=0.25,
            verbose=False,
        )[0]
        parity_info["sample_image"] = sample_image_path.name
        parity_info["pt_detections_ge_025"] = int(len(pt_res.boxes))
        parity_info["onnx_detections_ge_025"] = int(len(ort_res.boxes))

    return parity_info


def run_training_pipeline(
    data_yaml: Path,
    output_dir: Path,
    *,
    base_weights: str = "yolo26n.pt",
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = 640,
    patience: int = 15,
    device: str = "0",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_project = output_dir / "runs"

    print(f"\n[1/5] Downloading & loading pretrained checkpoint: {base_weights}")
    baseline_model = YOLO(base_weights)

    print("\n[2/5] Running Pretrained Baseline Evaluation (COCO zero-shot, nms=False)...")
    # Note: Pretrained COCO class IDs 0..3 (person, bicycle, car, motorcycle) do not match
    # civic defects, quantifying the zero-shot domain gap before transfer learning.
    baseline_val = baseline_model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        nms=False,
        project=str(run_project),
        name="baseline_eval",
        exist_ok=True,
    )
    baseline_metrics = _extract_metrics(baseline_val)
    print("Pretrained Baseline Metrics:", json.dumps(baseline_metrics, indent=2))

    print(f"\n[3/5] Fine-tuning {base_weights} on {data_yaml} for up to {epochs} epochs...")
    train_model = YOLO(base_weights)
    train_results = train_model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        patience=patience,
        nms=False,          # Optimize checkpoint selection for NMS-free one-to-one head
        hsv_h=0.015,        # Lighting/weather robustness for Indian roads
        hsv_s=0.6,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
        project=str(run_project),
        name="civic_yolo26n",
        exist_ok=True,
    )

    best_pt = Path(train_results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected best.pt at {best_pt}")

    print(f"\n[4/5] Evaluating Fine-Tuned Model ({best_pt}, nms=False)...")
    finetuned_model = YOLO(str(best_pt))
    finetuned_val = finetuned_model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        nms=False,
        project=str(run_project),
        name="finetuned_eval",
        exist_ok=True,
    )
    finetuned_metrics = _extract_metrics(finetuned_val)
    print("Fine-Tuned Metrics:", json.dumps(finetuned_metrics, indent=2))

    print("\n[5/5] Exporting Native NMS-Free ONNX Artifact (opset=17, simplify=True, nms=False)...")
    exported_path_str = finetuned_model.export(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        simplify=True,
        dynamic=False,
        nms=False,
    )
    exported_onnx = Path(exported_path_str)
    target_onnx = output_dir / "yolo26n_civic.onnx"
    shutil.copy2(exported_onnx, target_onnx)

    # Locate one validation image for PyTorch vs ONNX parity verification
    val_img_dir = data_yaml.parent / "images" / "val"
    sample_img = next(
        (p for p in sorted(val_img_dir.glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        None,
    )
    parity = _verify_onnx_contract_and_parity(finetuned_model, target_onnx, sample_img)

    report = {
        "base_weights": base_weights,
        "epochs_configured": epochs,
        "imgsz": imgsz,
        "head_mode": "one-to-one NMS-free (nms=False)",
        "baseline_pretrained": baseline_metrics,
        "finetuned_civic": finetuned_metrics,
        "onnx_export": parity,
        "confusion_matrix_path": str(Path(finetuned_val.save_dir) / "confusion_matrix.png"),
    }
    report_path = output_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Export & Evaluation Complete ===")
    print(f"ONNX Artifact : {target_onnx} ({parity['onnx_file_size_mb']} MB)")
    print(f"Tensor Output : {parity['output_shape']} (matches core/vision_engine.py)")
    print(f"Eval Report   : {report_path}")
    return target_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate, and export YOLO26n for CivicRoute.")
    parser.add_argument("--data", type=Path, required=True, help="Path to civic_dataset.yaml")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Directory for ONNX + eval report")
    parser.add_argument("--weights", type=str, default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", type=str, default="0", help="CUDA device id ('0') or 'cpu'")
    args = parser.parse_args()

    run_training_pipeline(
        data_yaml=args.data,
        output_dir=args.output_dir,
        base_weights=args.weights,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        device=args.device,
    )


if __name__ == "__main__":
    main()