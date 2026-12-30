"""Runtime settings. Every value can be overridden in backend/.env or the environment.

The defaults are tuned for a CPU-only laptop with less than 8 GB of RAM:
  * YOLO11n (PT/ONNX)  ~6 MB     object detection (live mode runs at 416px)
  * RapidOCR (ONNX)    ~15 MB    fast OCR (~150-400 ms), falls back to EasyOCR
  * Depth Field        <15 ms    heuristic multi-cue or Depth Anything V2 ONNX if present
  * SmolVLM-256M       ~0.5-1 GB grounded scene description & visual Q&A (optional INT8)
  * faster-whisper     optional  offline STT fallback via POST /transcribe
No API keys are needed; everything runs locally after the first model download.
"""

# Overview: Centralized runtime configuration imported by main.py, models.py, pipeline.py,
# and export_onnx.py. Relies on stdlib os/pathlib plus optional python-dotenv so unit tests
# and mock mode run without extra dependencies.

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # allow running minimal tests/mock mode without python-dotenv
    def load_dotenv(*_args, **_kwargs):
        return False

# Load backend/.env relative to this file so uvicorn works regardless of shell CWD.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


# ---- Typed environment-variable parsers --------------------------------------------------
# Empty or whitespace-only env values fall back to defaults instead of raising ValueError.


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else float(value)


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else int(value)


def _list(name: str, default: str) -> list[str]:
    return [part.strip() for part in os.getenv(name, default).split(",") if part.strip()]


# General
# Setting USE_MOCK=true skips importing ML dependencies (torch, cv2, transformers) in main.py.
USE_MOCK = _bool("USE_MOCK", False)
PRELOAD_MODELS = _bool("PRELOAD_MODELS", True)
# Cap CPU intra-op threads to [1, 4] to avoid oversubscription/context-switch thrashing on laptops.
TORCH_THREADS = _int("TORCH_THREADS", max(1, min(4, (os.cpu_count() or 4))))
# Longest image side (px) allowed past decode_image(); bounds memory and OpenCV/ML latency.
MAX_IMAGE_PX = _int("MAX_IMAGE_PX", 1024)
CORS_ORIGINS = _list("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
LOG_DIR = Path(os.getenv("LOG_DIR", str(BASE_DIR / "logs")))
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", str(BASE_DIR / "weights")))

# Object detection (Ultralytics YOLO, auto-uses .onnx if exported)
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo11n.pt")
# Prefer weights/<stem>.onnx exported by export_onnx.py for faster CPU runtime via ONNX Runtime.
YOLO_USE_ONNX = _bool("YOLO_USE_ONNX", True)
# Baseline confidence before per-class CONF_DELTA shifts in spatial.py (hazards lower, clutter higher).
YOLO_CONF = _float("YOLO_CONF", 0.35)
# 640px for one-shot accuracy; 320px default in live mode cuts CPU compute ~4x for responsive polling.
YOLO_IMGSZ = _int("YOLO_IMGSZ", 640)
YOLO_LIVE_IMGSZ = _int("YOLO_LIVE_IMGSZ", 320)
YOLO_MAX_OBJECTS = _int("YOLO_MAX_OBJECTS", 20)
# Ignore boxes covering < 0.25% of frame area to filter distant speckles/false positives.
YOLO_MIN_BOX_AREA = _float("YOLO_MIN_BOX_AREA", 0.0025)

# Temporal tracking & perceptual frame cache
# confirm_frames=1 announces detections immediately in live mode; raise to 2+ to suppress flicker.
TRACK_CONFIRM_FRAMES = _int("TRACK_CONFIRM_FRAMES", 1)
TRACK_IOU_THRESHOLD = _float("TRACK_IOU_THRESHOLD", 0.30)
# Unseen tracks older than 4 s are pruned (emitting "departed" for announced people/hazards).
TRACK_MAX_AGE_S = _float("TRACK_MAX_AGE_S", 4.0)
# Reuse non-live results for 12 s when 64-bit dHash differs by <= 4 bits (~6.25% bit flip tolerance).
CACHE_TTL_S = _float("CACHE_TTL_S", 12.0)
CACHE_MAX_HAMMING = _int("CACHE_MAX_HAMMING", 4)

# Image preprocessing
# Enables LAB-space CLAHE contrast boost only on dark frames (mean L < 65) in spatial.enhance_for_vision.
LOW_LIGHT_ENHANCE = _bool("LOW_LIGHT_ENHANCE", True)

# Text recognition (RapidOCR ONNX preferred, EasyOCR fallback)
OCR_ENABLED = _bool("OCR_ENABLED", True)
# "auto" tries rapidocr-onnxruntime first, falling back to CPU EasyOCR if unavailable.
OCR_ENGINE = os.getenv("OCR_ENGINE", "auto").strip().lower()
OCR_LANGS = _list("OCR_LANGS", "en")
OCR_MIN_CONF = _float("OCR_MIN_CONF", 0.40)
# Downscale OCR input to <= 960px longest side; box coordinates are scaled back to original pixels.
OCR_MAX_PX = _int("OCR_MAX_PX", 960)
# Runs cheap (~5-12 ms) Sobel-X stroke gate before invoking OCR on blank/non-text scenes.
OCR_FAST_GATE = _bool("OCR_FAST_GATE", True)

# Spatial depth / proximity field
DEPTH_ENABLED = _bool("DEPTH_ENABLED", True)
# "auto" loads weights/depth_anything_v2_vits.onnx if present, else falls back to heuristic depth.
DEPTH_ENGINE = os.getenv("DEPTH_ENGINE", "auto").strip().lower()
# Compact 24x14 (336-cell, ~16:9) normalized proximity grid keeps JSON payloads tiny for the heatmap.
DEPTH_GRID_W = _int("DEPTH_GRID_W", 24)
DEPTH_GRID_H = _int("DEPTH_GRID_H", 14)

# Scene description (Hugging Face vision-language model)
VLM_ENABLED = _bool("VLM_ENABLED", True)
VLM_MODEL = os.getenv("VLM_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct")
# Single 512px image tile limits visual tokens (~64) so CPU generation finishes quickly.
VLM_IMAGE_PX = _int("VLM_IMAGE_PX", 512)
# 36 new tokens ~= one crisp spoken sentence, minimizing autoregressive decode latency on CPU.
VLM_MAX_NEW_TOKENS = _int("VLM_MAX_NEW_TOKENS", 36)
# PyTorch dynamic INT8 quantization on Linear layers cuts VLM RAM footprint and speeds up CPU matmuls.
VLM_QUANTIZE_INT8 = _bool("VLM_QUANTIZE_INT8", True)

# Optional offline STT fallback (faster-whisper, lazy loaded on POST /transcribe)
STT_ENABLED = _bool("STT_ENABLED", True)
STT_MODEL = os.getenv("STT_MODEL", "tiny.en")
