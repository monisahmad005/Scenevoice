"""Runtime settings. Every value can be overridden in backend/.env or the environment.

The defaults are tuned for a CPU-only laptop with less than 8 GB of RAM:
  * YOLO11n (PT/ONNX)  ~6 MB     object detection (live mode runs at 416px)
  * RapidOCR (ONNX)    ~15 MB    fast OCR (~150-400 ms), falls back to EasyOCR
  * Depth Field        <15 ms    heuristic multi-cue or Depth Anything V2 ONNX if present
  * SmolVLM-256M       ~0.5-1 GB grounded scene description & visual Q&A (optional INT8)
  * faster-whisper     optional  offline STT fallback via POST /transcribe
No API keys are needed; everything runs locally after the first model download.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # allow running minimal tests/mock mode without python-dotenv
    def load_dotenv(*_args, **_kwargs):
        return False

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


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
USE_MOCK = _bool("USE_MOCK", False)
PRELOAD_MODELS = _bool("PRELOAD_MODELS", True)
TORCH_THREADS = _int("TORCH_THREADS", max(1, min(4, (os.cpu_count() or 4))))
MAX_IMAGE_PX = _int("MAX_IMAGE_PX", 1024)
CORS_ORIGINS = _list("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
LOG_DIR = Path(os.getenv("LOG_DIR", str(BASE_DIR / "logs")))
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", str(BASE_DIR / "weights")))

# Object detection (Ultralytics YOLO, auto-uses .onnx if exported)
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo11n.pt")
YOLO_USE_ONNX = _bool("YOLO_USE_ONNX", True)
YOLO_CONF = _float("YOLO_CONF", 0.35)
YOLO_IMGSZ = _int("YOLO_IMGSZ", 640)
YOLO_LIVE_IMGSZ = _int("YOLO_LIVE_IMGSZ", 416)
YOLO_MAX_OBJECTS = _int("YOLO_MAX_OBJECTS", 20)
YOLO_MIN_BOX_AREA = _float("YOLO_MIN_BOX_AREA", 0.0025)

# Temporal tracking & perceptual frame cache
TRACK_CONFIRM_FRAMES = _int("TRACK_CONFIRM_FRAMES", 2)
TRACK_IOU_THRESHOLD = _float("TRACK_IOU_THRESHOLD", 0.30)
TRACK_MAX_AGE_S = _float("TRACK_MAX_AGE_S", 4.0)
CACHE_TTL_S = _float("CACHE_TTL_S", 12.0)
CACHE_MAX_HAMMING = _int("CACHE_MAX_HAMMING", 4)

# Image preprocessing
LOW_LIGHT_ENHANCE = _bool("LOW_LIGHT_ENHANCE", True)

# Text recognition (RapidOCR ONNX preferred, EasyOCR fallback)
OCR_ENABLED = _bool("OCR_ENABLED", True)
OCR_ENGINE = os.getenv("OCR_ENGINE", "auto").strip().lower()
OCR_LANGS = _list("OCR_LANGS", "en")
OCR_MIN_CONF = _float("OCR_MIN_CONF", 0.40)
OCR_MAX_PX = _int("OCR_MAX_PX", 960)
OCR_FAST_GATE = _bool("OCR_FAST_GATE", True)

# Spatial depth / proximity field
DEPTH_ENABLED = _bool("DEPTH_ENABLED", True)
DEPTH_ENGINE = os.getenv("DEPTH_ENGINE", "auto").strip().lower()
DEPTH_GRID_W = _int("DEPTH_GRID_W", 24)
DEPTH_GRID_H = _int("DEPTH_GRID_H", 14)

# Scene description (Hugging Face vision-language model)
VLM_ENABLED = _bool("VLM_ENABLED", True)
VLM_MODEL = os.getenv("VLM_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct")
VLM_IMAGE_PX = _int("VLM_IMAGE_PX", 512)
VLM_MAX_NEW_TOKENS = _int("VLM_MAX_NEW_TOKENS", 36)
VLM_QUANTIZE_INT8 = _bool("VLM_QUANTIZE_INT8", True)

# Optional offline STT fallback (faster-whisper, lazy loaded on POST /transcribe)
STT_ENABLED = _bool("STT_ENABLED", True)
STT_MODEL = os.getenv("STT_MODEL", "tiny.en")
