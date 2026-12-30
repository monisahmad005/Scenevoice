"""Export YOLO11n to ONNX format inside backend/weights/ for faster CPU inference.

Usage (from backend/ with venv active):
    python export_onnx.py

Optional monocular depth model:
    Place `depth_anything_v2_vits.onnx` inside `backend/weights/` and SceneVoice will
    automatically switch from the multi-cue heuristic depth field to real monocular depth.
"""

# Overview: One-time offline utility converting PyTorch YOLO weights (.pt) to ONNX (.onnx)
# using Ultralytics for faster CPU execution via ONNX Runtime. Once placed in WEIGHTS_DIR,
# models._load_detector() auto-detects and prefers the .onnx artifact without config edits.

from __future__ import annotations

import shutil
from pathlib import Path

import config


def main() -> int:
    """Export the configured YOLO checkpoint to a dynamic, simplified ONNX graph."""
    # Lazy import keeps script startup light if Ultralytics is not needed at import time.
    from ultralytics import YOLO

    config.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    pt_name = config.YOLO_MODEL
    pt_path = config.WEIGHTS_DIR / pt_name
    # Prefer a local checkpoint in weights/; fall back to bare model name so Ultralytics downloads it.
    target = str(pt_path) if pt_path.exists() or "/" not in pt_name else pt_name

    print(f"[export] Loading {target} ...")
    model = YOLO(target)
    # dynamic=True allows one .onnx file to serve both still (640px) and live (320px) imgsz;
    # simplify=True runs ONNX graph optimization/constant folding for faster CPU inference.
    exported = Path(model.export(format="onnx", imgsz=config.YOLO_IMGSZ, dynamic=True, simplify=True))
    dest = config.WEIGHTS_DIR / (Path(pt_name).stem + ".onnx")
    # Ensure the final .onnx lands in WEIGHTS_DIR even when Ultralytics exports relative to CWD.
    if exported.resolve() != dest.resolve():
        shutil.move(str(exported), str(dest))
    print(f"[export] Saved ONNX detector to {dest}")
    print("[export] Restart the backend; models.py auto-detects and uses the .onnx file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
