"""Model registry: loads each model once, in the background, and reports its state.

Upgrades over v1:
  * Auto-uses weights/yolo11n.onnx when exported for faster CPU inference.
  * Prefers RapidOCR (ONNX, 5-10x faster on CPU) and falls back to EasyOCR automatically.
  * Supports optional weights/depth_anything_v2_vits.onnx monocular depth model,
    falling back gracefully to the <15 ms multi-cue heuristic proximity field.
  * Applies optional PyTorch dynamic INT8 quantization to the VLM on CPU.
  * Lazy-loads optional faster-whisper STT for POST /transcribe.
"""

# Overview: Singleton model registry coordinating CPU-tuned local inference engines:
#   * ultralytics YOLO (.onnx preferred, .pt fallback)
#   * rapidocr-onnxruntime (preferred) -> easyocr (fallback)
#   * onnxruntime Depth Anything V2 Small (optional) -> heuristic field (fallback)
#   * transformers BLIP / SmolVLM image-to-text (optional PyTorch dynamic INT8)
#   * faster-whisper CTranslate2 INT8 (lazy-loaded on /transcribe)
# Architecture: Sequential background preloading bounds peak RAM, three threading primitives
# isolate concurrent HTTP requests safely, and load errors degrade gracefully without crashing.

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import config

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


@dataclass
class ModelSlot:
    """Thread-safe lifecycle wrapper for one model backend (idle/loading/ready/error/disabled)."""

    key: str
    label: str
    model_id: str
    loader: Callable[[], Any]
    enabled: bool = True
    state: str = "idle"
    error: str | None = None
    load_ms: int | None = None
    instance: Any = None
    engine: str = ""
    # Signals waiting request threads as soon as load() finishes (success or failure).
    _ready: threading.Event = field(default_factory=threading.Event)
    # Prevents duplicate downloads/loads if background preload and a request race on idle.
    _load_lock: threading.Lock = field(default_factory=threading.Lock)
    # One inference at a time per model: these models are not thread-safe.
    run_lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self):
        # Unblock any caller waiting on a disabled slot immediately.
        if not self.enabled:
            self.state = "disabled"
            self._ready.set()

    def load(self) -> None:
        """Load the model once under _load_lock; records errors instead of raising."""
        if not self.enabled:
            return
        with self._load_lock:
            if self.state in ("ready", "error"):
                return
            self.state = "loading"
            started = time.perf_counter()
            try:
                loaded = self.loader()
                # Loaders may return (instance, meta) so fallbacks override label/model_id/engine.
                if isinstance(loaded, tuple) and len(loaded) == 2:
                    self.instance, meta = loaded
                    if isinstance(meta, dict):
                        self.label = meta.get("label", self.label)
                        self.model_id = meta.get("model_id", self.model_id)
                        self.engine = meta.get("engine", self.engine)
                else:
                    self.instance = loaded
                self.state = "ready"
            except Exception as exc:  # report the failure instead of crashing the server
                self.error = f"{type(exc).__name__}: {exc}"[:300]
                self.state = "error"
                print(f"[models] {self.key} failed to load: {self.error}")
            finally:
                self.load_ms = int((time.perf_counter() - started) * 1000)
                self._ready.set()
        if self.state == "ready":
            print(f"[models] {self.key} ready in {self.load_ms} ms ({self.model_id})")

    def get(self, wait_s: float = 0.0):
        """Return the loaded model, waiting up to wait_s seconds if it is still loading."""
        # Lazy trigger supports slots skipped during preload (e.g., optional faster-whisper STT).
        if self.state == "idle" and self.enabled:
            threading.Thread(target=self.load, daemon=True).start()
        if wait_s > 0:
            self._ready.wait(wait_s)
        return self.instance if self.state == "ready" else None

    def describe(self) -> dict:
        """Serialize current slot status for GET /health."""
        return {
            "label": self.label,
            "model": self.model_id,
            "engine": self.engine or self.key,
            "state": self.state,
            "load_ms": self.load_ms,
            "error": self.error,
        }


def _configure_torch():
    """Import PyTorch lazily and cap CPU intra-op threads to prevent laptop thrashing."""
    import torch

    torch.set_num_threads(config.TORCH_THREADS)
    return torch


def _short_name(model_id: str) -> str:
    """Strip repo prefixes and common suffixes to produce compact UI model badges."""
    name = model_id.split("/")[-1]
    return name.replace("-Instruct", "").replace("-image-captioning", "").replace(".pt", "").replace(".onnx", "")


# ---- Loaders --------------------------------------------------------------------------


def _load_detector():
    """Load YOLO detector, preferring exported ONNX weights over PyTorch .pt when enabled."""
    _configure_torch()
    from ultralytics import YOLO

    config.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    weights = config.YOLO_MODEL
    local_pt = config.WEIGHTS_DIR / weights
    onnx_name = weights.replace(".pt", ".onnx") if weights.endswith(".pt") else weights
    local_onnx = config.WEIGHTS_DIR / onnx_name

    # Auto-switch to ONNX if export_onnx.py generated weights/<stem>.onnx; otherwise load .pt.
    if config.YOLO_USE_ONNX and local_onnx.exists():
        model = YOLO(str(local_onnx), task="detect")
        meta = {"label": f"{_short_name(weights).replace('yolo', 'YOLO')} (ONNX)", "model_id": onnx_name, "engine": "onnx"}
    else:
        target = str(local_pt) if local_pt.exists() or "/" not in weights else weights
        model = YOLO(target)
        meta = {"label": _short_name(weights).replace("yolo", "YOLO"), "model_id": weights, "engine": "pytorch"}

    # Dummy 320x320 warmup pays first-inference graph/allocator overhead at startup.
    if np is not None:
        model.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320, verbose=False)
    return model, meta


class _RapidOCRAdapter:
    """Thin wrapper aligning RapidOCR output to EasyOCR's (points, text, conf) shape."""

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR()

    def readtext(self, image, **_kwargs):
        # Ignores EasyOCR-specific kwargs so pipeline.py stays engine-agnostic.
        result, _ = self.engine(image)
        if not result:
            return []
        return [(item[0], str(item[1]), float(item[2])) for item in result]


def _load_ocr():
    """Load RapidOCR (ONNX) first when engine is 'auto', falling back to CPU EasyOCR."""
    preferred = config.OCR_ENGINE
    if preferred in ("auto", "rapidocr"):
        try:
            adapter = _RapidOCRAdapter()
            return adapter, {"label": "RapidOCR (ONNX)", "model_id": "rapidocr-onnxruntime", "engine": "rapidocr"}
        except Exception as exc:
            # Explicit 'rapidocr' fails loudly; 'auto' degrades gracefully to EasyOCR.
            if preferred == "rapidocr":
                raise
            print(f"[models] RapidOCR unavailable ({exc}); falling back to EasyOCR")

    _configure_torch()
    import easyocr

    reader = easyocr.Reader(config.OCR_LANGS, gpu=False, verbose=False)
    return reader, {"label": "EasyOCR", "model_id": f"easyocr ({'+'.join(config.OCR_LANGS)})", "engine": "easyocr"}


class _ONNXDepthEstimator:
    """Optional Depth Anything V2 Small ONNX monocular depth model."""

    def __init__(self, model_path: str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = config.TORCH_THREADS
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_grid(self, image, grid_w: int, grid_h: int) -> list[list[float]]:
        """Run monocular depth inference and downsample to a normalized [grid_h][grid_w] map."""
        import cv2

        # 252x252 is divisible by DINOv2's 14px ViT patch size; apply standard ImageNet normalization.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        inp = cv2.resize(rgb, (252, 252), interpolation=cv2.INTER_AREA).astype("float32") / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        # Convert HWC -> NCHW batch tensor expected by ONNX Runtime.
        inp = ((inp - mean) / std).transpose(2, 0, 1)[None, ...]
        depth = self.session.run(None, {self.input_name: inp})[0].squeeze()
        # Min-max normalize relative disparity/depth to [0, 1]; 1e-6 guards against flat frames.
        dmin, dmax = float(depth.min()), float(depth.max())
        norm = (depth - dmin) / max(1e-6, dmax - dmin)
        small = cv2.resize(norm.astype("float32"), (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        return [[round(float(v), 3) for v in row] for row in small]


def _load_depth():
    """Load Depth Anything V2 ONNX if present, else select the multi-cue heuristic sentinel."""
    candidate = config.WEIGHTS_DIR / "depth_anything_v2_vits.onnx"
    if config.DEPTH_ENGINE in ("auto", "onnx") and candidate.exists():
        estimator = _ONNXDepthEstimator(str(candidate))
        return estimator, {"label": "Depth Anything V2", "model_id": candidate.name, "engine": "onnx"}
    return "heuristic", {"label": "Multi-cue Depth", "model_id": "perspective+edge+box", "engine": "heuristic"}


class _HFDescriber:
    """Wraps a small Hugging Face image-to-text model behind one describe() call."""

    def __init__(self, model_id: str):
        torch = _configure_torch()
        self.torch = torch
        self.model_id = model_id
        self.quantized = False
        # Route BLIP checkpoints through conditional captioning; others (e.g., SmolVLM) use chat templates.
        self.kind = "caption" if "blip" in model_id.lower() else "chat"
        if self.kind == "caption":
            from transformers import BlipForConditionalGeneration, BlipProcessor

            self.processor = BlipProcessor.from_pretrained(model_id)
            self.model = BlipForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32)
        else:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            # One 512 px tile instead of several: ~64 image tokens, fast on a laptop CPU.
            self.processor = AutoProcessor.from_pretrained(
                model_id,
                do_image_splitting=False,
                size={"longest_edge": config.VLM_IMAGE_PX},
            )
            # low_cpu_mem_usage avoids holding duplicate FP32 copies in RAM while loading weights.
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=torch.float32, low_cpu_mem_usage=True
            )
        self.model.eval()
        # Dynamic INT8 quantization compresses nn.Linear weights and accelerates CPU matmuls;
        # falls back cleanly to FP32 if the PyTorch build/backend lacks qint8 kernels.
        if config.VLM_QUANTIZE_INT8:
            try:
                self.model = torch.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8
                )
                self.quantized = True
                print(f"[models] INT8 dynamic quantization enabled for {model_id}")
            except Exception as exc:
                print(f"[models] INT8 quantization skipped ({exc}); using float32")

    def describe(self, image, prompt: str, max_new_tokens: int | None = None) -> str:
        """Generate a short greedy scene description or VQA answer under inference_mode."""
        torch = self.torch
        tokens = max_new_tokens or config.VLM_MAX_NEW_TOKENS
        # inference_mode() disables autograd tracking and view metadata overhead on CPU.
        with torch.inference_mode():
            if self.kind == "caption":
                inputs = self.processor(images=image, text="a photography of", return_tensors="pt")
                output = self.model.generate(**inputs, max_new_tokens=tokens, num_beams=1)
                return self.processor.decode(output[0], skip_special_tokens=True)
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(text=text, images=[image], return_tensors="pt")
            # Greedy decoding (do_sample=False) yields deterministic phrasing; repetition_penalty
            # discourages loops on small quantized VLMs.
            output = self.model.generate(
                **inputs,
                max_new_tokens=tokens,
                do_sample=False,
                repetition_penalty=1.12,
            )
            # Slice off prompt tokens so only the newly generated assistant reply is decoded.
            new_tokens = output[:, inputs["input_ids"].shape[1] :]
            return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def _load_vlm():
    """Load and warm up the Hugging Face VLM so the first real scan skips JIT overhead."""
    describer = _HFDescriber(config.VLM_MODEL)
    from PIL import Image

    describer.describe(Image.new("RGB", (64, 64), (120, 120, 120)), "Describe this image.", max_new_tokens=6)
    suffix = " (INT8)" if describer.quantized else ""
    return describer, {
        "label": f"{_short_name(config.VLM_MODEL)}{suffix}",
        "model_id": config.VLM_MODEL,
        "engine": "pytorch-int8" if describer.quantized else "pytorch-fp32",
    }


def _load_stt():
    """Lazy-load optional faster-whisper (CTranslate2 INT8) for POST /transcribe."""
    from faster_whisper import WhisperModel

    model = WhisperModel(config.STT_MODEL, device="cpu", compute_type="int8")
    return model, {"label": f"Whisper ({config.STT_MODEL})", "model_id": config.STT_MODEL, "engine": "faster-whisper-int8"}


# Global registry of singleton model slots queried by pipeline.py and main.py.
SLOTS: dict[str, ModelSlot] = {
    "detector": ModelSlot("detector", _short_name(config.YOLO_MODEL).replace("yolo", "YOLO"), config.YOLO_MODEL, _load_detector, engine="pytorch"),
    "ocr": ModelSlot("ocr", "OCR", config.OCR_ENGINE, _load_ocr, enabled=config.OCR_ENABLED, engine=config.OCR_ENGINE),
    "depth": ModelSlot("depth", "Multi-cue Depth", "perspective+edge+box", _load_depth, enabled=config.DEPTH_ENABLED, engine="heuristic"),
    "vlm": ModelSlot("vlm", _short_name(config.VLM_MODEL), config.VLM_MODEL, _load_vlm, enabled=config.VLM_ENABLED, engine="pytorch"),
    "stt": ModelSlot("stt", f"Whisper ({config.STT_MODEL})", config.STT_MODEL, _load_stt, enabled=config.STT_ENABLED, engine="optional"),
}


def preload_in_background() -> None:
    """Load vision models sequentially to keep peak RAM low (STT stays lazy)."""

    def run():
        # Fastest/critical safety model loads first so live alerts become usable earliest.
        for key in ("detector", "depth", "ocr", "vlm"):
            SLOTS[key].load()

    # Daemon thread ensures shutdown is never blocked if a download hangs.
    threading.Thread(target=run, name="model-preload", daemon=True).start()


def status() -> dict:
    """Return status dicts for all registered model slots."""
    return {key: slot.describe() for key, slot in SLOTS.items()}
