# CivicRoute Vision Artifacts (`models/`)

This directory holds the lightweight, CPU-optimized ONNX model exported from Ultralytics `yolo26n.pt` (2.4M parameters, native NMS-free end-to-end architecture).

## Expected Production Artifact
- **Filename:** `yolo26n_civic.onnx`
- **Input Tensor:** `[1, 3, 640, 640]` (`float32`, RGB normalized `[0.0, 1.0]`, letterboxed)
- **Classes (4):**
  - `0`: `pothole`
  - `1`: `garbage_pile`
  - `2`: `street_light`
  - `3`: `open_drain_manhole`

## Operating Modes
1. **Stub / Demo Mode (Steps 1–7):** When `yolo26n_civic.onnx` is not yet present, `core/vision_engine.py` runs in deterministic stub mode so the full geo-routing, fallback state machine, and Streamlit UI can be tested end-to-end on CPU.
2. **ONNX Inference Mode (Step 8+):** Once fine-tuned on Google Colab T4 GPU and exported via `training/train_and_eval_colab.py`, place `yolo26n_civic.onnx` in this directory for sub-100ms CPU inference.