"""Export YOLO11n to ONNX format inside backend/weights/ for faster CPU inference.

Usage (from backend/ with venv active):
    python export_onnx.py

Optional monocular depth model:
    Place `depth_anything_v2_vits.onnx` inside `backend/weights/` and SceneVoice will
    automatically switch from the multi-cue heuristic depth field to real monocular depth.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import config


def main() -> int:
    from ultralytics import YOLO

    config.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    pt_name = config.YOLO_MODEL
    pt_path = config.WEIGHTS_DIR / pt_name
    target = str(pt_path) if pt_path.exists() or "/" not in pt_name else pt_name

    print(f"[export] Loading {target} ...")
    model = YOLO(target)
    exported = Path(model.export(format="onnx", imgsz=config.YOLO_IMGSZ, dynamic=True, simplify=True))
    dest = config.WEIGHTS_DIR / (Path(pt_name).stem + ".onnx")
    if exported.resolve() != dest.resolve():
        shutil.move(str(exported), str(dest))
    print(f"[export] Saved ONNX detector to {dest}")
    print("[export] Restart the backend; models.py auto-detects and uses the .onnx file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
