"""Analysis pipeline:
OpenCV decode -> dHash cache -> optional CLAHE low-light boost -> YOLO objects (with per-class
thresholds + class-aware metric distance + IoU tracking) -> depth/proximity grid ->
gated RapidOCR/EasyOCR -> grounded VLM description / Visual Q&A.

Supports both one-shot analyze_image() and progressive streaming analyze_stream() so the UI
speaks detected objects & hazards in ~150-250 ms instead of waiting for the VLM to finish.
"""

# Overview: End-to-end vision orchestration layer linking OpenCV preprocessing, `models.SLOTS`
# inference backends, and `spatial` geometry/tracking/caching utilities.
# Libraries: OpenCV (cv2), NumPy, stdlib (base64, re, time, uuid), plus PIL (lazy, in VLM stage).

from __future__ import annotations

import base64
import re
import time
import uuid
from typing import Iterator, Optional

import cv2
import numpy as np

import config
import spatial
from models import SLOTS

TASKS = ("objects", "text", "describe")
# Process-wide singletons shared across requests (both classes guard internal state with locks).
TRACKER = spatial.SceneTracker(
    iou_threshold=config.TRACK_IOU_THRESHOLD,
    confirm_frames=config.TRACK_CONFIRM_FRAMES,
    max_age_s=config.TRACK_MAX_AGE_S,
)
CACHE = spatial.FrameCache(ttl_s=config.CACHE_TTL_S, max_hamming=config.CACHE_MAX_HAMMING)


class ImageError(ValueError):
    """The submitted image is missing or cannot be decoded (client error)."""


class ModelUnavailable(RuntimeError):
    """No model could serve the request (server error)."""


def _ms(start: float) -> int:
    """Elapsed integer milliseconds since a time.perf_counter() timestamp."""
    return int((time.perf_counter() - start) * 1000)


# ---- Image --------------------------------------------------------------------------------


def decode_image(data_url) -> np.ndarray:
    """Decode a base64 JPEG/PNG data URL into a BGR OpenCV frame capped at MAX_IMAGE_PX."""
    if not data_url or not isinstance(data_url, str):
        raise ImageError("No image was received. Capture a frame or choose a photo.")
    # Strip optional "data:image/...;base64," prefix so raw base64 strings are also accepted.
    payload = data_url.split(",", 1)[1] if data_url.startswith("data:") and "," in data_url else data_url
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise ImageError("The image data is not valid. Try capturing again.") from exc
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageError("The image could not be read. Try capturing again.")
    height, width = image.shape[:2]
    longest = max(height, width)
    # Cap resolution up front with INTER_AREA (aliasing-free downsampling) to bound CPU/RAM cost.
    if longest > config.MAX_IMAGE_PX:
        scale = config.MAX_IMAGE_PX / longest
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def image_quality(image: np.ndarray) -> list[str]:
    """Cheap OpenCV checks that turn into actionable advice for the user."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    tips = []
    # Mean luminance [0..255]: <45 indicates underexposure; >225 indicates glare/washout.
    brightness = float(gray.mean())
    if brightness < 45:
        tips.append("The image is very dark. Low-light boost was applied, or turn on a light.")
    elif brightness > 225:
        tips.append("The image is very bright. Avoid pointing directly at a light or window.")
    # Variance of the Laplacian measures high-frequency edge sharpness; <25 flags motion/focus blur.
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 25:
        tips.append("The image looks blurry. Hold the camera still for a moment.")
    return tips


# ---- Stages -------------------------------------------------------------------------------


def detect_objects(image: np.ndarray, *, live: bool = False) -> list[dict]:
    """Run YOLO detection, apply per-class thresholds, attach metric positions, and rank."""
    # Wait up to 30 s on cold start before raising ModelUnavailable (HTTP 503).
    model = SLOTS["detector"].get(wait_s=30)
    if model is None:
        raise ModelUnavailable("Object detection is not available yet.")
    height, width = image.shape[:2]
    frame_area = float(max(1, width * height))
    imgsz = config.YOLO_LIVE_IMGSZ if live else config.YOLO_IMGSZ
    # Run detector at lowest class threshold, then filter per-class so hazards keep high recall
    # while noisy indoor classes require higher confidence.
    min_req_conf = max(0.20, config.YOLO_CONF - 0.10)
    # Serialize detector calls because Ultralytics/ONNX sessions are not thread-safe.
    with SLOTS["detector"].run_lock:
        results = model.predict(image, conf=min_req_conf, imgsz=imgsz, verbose=False)
    objects = []
    for result in results:
        names = result.names
        for box in result.boxes:
            label = str(names[int(box.cls[0])])
            conf = float(box.conf[0])
            if conf < spatial.class_threshold(label, config.YOLO_CONF):
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            # Filter tiny speck boxes below YOLO_MIN_BOX_AREA (default 0.25% of frame area).
            if (bw * bh) / frame_area < config.YOLO_MIN_BOX_AREA:
                continue
            rect = [round(x1), round(y1), round(bw), round(bh)]
            pos = spatial.estimate_position(label, rect, width, height)
            objects.append(
                {
                    "label": label,
                    "confidence": round(conf, 3),
                    "box": rect,
                    "position": pos,
                    "confirmed": True,
                    "approaching": False,
                }
            )
    objects = spatial.rank_objects(objects)
    return objects[: config.YOLO_MAX_OBJECTS]


def compute_depth_grid(image: np.ndarray, objects: list[dict], *, live: bool = False) -> tuple[list[list[float]], str]:
    """Compute proximity heatmap via Depth Anything V2 ONNX (non-live) or multi-cue heuristic."""
    if not config.DEPTH_ENABLED:
        return [], "disabled"
    height, width = image.shape[:2]
    slot = SLOTS.get("depth")
    # Skip neural depth in live mode to keep per-frame polling latency low.
    if not live and slot and slot.state == "ready" and hasattr(slot.instance, "predict_grid"):
        try:
            with slot.run_lock:
                grid = slot.instance.predict_grid(image, config.DEPTH_GRID_W, config.DEPTH_GRID_H)
            return grid, "onnx"
        except Exception as exc:
            print(f"[pipeline] depth ONNX failed ({exc}); using heuristic")
    return (
        spatial.estimate_depth_grid(image, objects, width, height, config.DEPTH_GRID_W, config.DEPTH_GRID_H),
        "heuristic",
    )


def _group_lines(words: list[dict]) -> list[dict]:
    """Merge OCR word boxes into reading-order lines (top-to-bottom, left-to-right)."""
    words = sorted(words, key=lambda w: w["box"][1] + w["box"][3] / 2)
    lines: list[list[dict]] = []
    for word in words:
        cy = word["box"][1] + word["box"][3] / 2
        if lines:
            last = lines[-1]
            ref = sum(w["box"][1] + w["box"][3] / 2 for w in last) / len(last)
            avg_h = sum(w["box"][3] for w in last) / len(last)
            # Group words whose vertical centers fall within 48% of the taller box height.
            if abs(cy - ref) < 0.48 * max(avg_h, word["box"][3]):
                last.append(word)
                continue
        lines.append([word])
    merged = []
    for line in lines:
        line.sort(key=lambda w: w["box"][0])
        x1 = min(w["box"][0] for w in line)
        y1 = min(w["box"][1] for w in line)
        x2 = max(w["box"][0] + w["box"][2] for w in line)
        y2 = max(w["box"][1] + w["box"][3] for w in line)
        merged.append(
            {
                "value": " ".join(w["value"] for w in line),
                "confidence": round(sum(w["confidence"] for w in line) / len(line), 3),
                "box": [x1, y1, x2 - x1, y2 - y1],
            }
        )
    return spatial.clean_ocr_lines(merged)


def read_text(image: np.ndarray, *, force: bool = False) -> tuple[list[dict], bool, str]:
    """Return (lines, skipped_by_gate, engine_name)."""
    # Fast Sobel-X stroke gate skips OCR on blank scenes unless the user asked for text-only.
    if config.OCR_FAST_GATE and not force and not spatial.has_text_candidates(image):
        return [], True, "gated"
    slot = SLOTS["ocr"]
    reader = slot.get(wait_s=60)
    if reader is None:
        raise ModelUnavailable("Text reading is not available yet.")
    height, width = image.shape[:2]
    scale = min(1.0, config.OCR_MAX_PX / max(height, width))
    work = cv2.resize(image, (round(width * scale), round(height * scale))) if scale < 1 else image
    # Greedy decoding + mag_ratio=1.0 keep CPU OCR fast; RapidOCR adapter ignores EasyOCR kwargs.
    with slot.run_lock:
        raw = reader.readtext(work, decoder="greedy", batch_size=4, canvas_size=config.OCR_MAX_PX, mag_ratio=1.0)
    words = []
    for points, value, confidence in raw:
        value = re.sub(r"\s+", " ", str(value)).strip()
        if len(value) < 2 or float(confidence) < config.OCR_MIN_CONF:
            continue
        # Project polygon coordinates from resized working image back to original frame pixels.
        xs = [float(p[0]) / scale for p in points]
        ys = [float(p[1]) / scale for p in points]
        words.append(
            {
                "value": value,
                "confidence": float(confidence),
                "box": [round(min(xs)), round(min(ys)), round(max(xs) - min(xs)), round(max(ys) - min(ys))],
            }
        )
    return _group_lines(words), False, slot.engine or "ocr"


# Strips chatty boilerplate prefixes so TTS starts immediately with the scene content.
_PREFIXES = re.compile(
    r"^(?:(?:in|in front of)\s+)?(?:the|this)\s+(?:image|picture|photo|photograph|scene)"
    r"(?:\s*,?\s*(?:we\s+can\s+see|there\s+(?:is|are))|\s+(?:shows|depicts|features|contains|is of|captures|displays))\s+",
    re.IGNORECASE,
)


def clean_description(text: str) -> str:
    """Normalize VLM output into <= 2 deduplicated, punctuated sentences (<= 240 chars) for TTS."""
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"^(assistant|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^a photography of\s+", "", text, flags=re.IGNORECASE)
    text = _PREFIXES.sub("", text)
    if not text:
        return ""
    sentences = re.findall(r"[^.!?]+[.!?]?", text)
    kept = []
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and sentence.lower() not in (s.lower() for s in kept):
            kept.append(sentence)
        if len(kept) == 2:
            break
    text = " ".join(kept)
    # Trim on a word boundary so spoken output never ends mid-word.
    if len(text) > 240:
        text = text[:240].rsplit(" ", 1)[0] + "."
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def describe_with_vlm(
    image: np.ndarray,
    objects: list[dict] | None = None,
    text_lines: list[dict] | None = None,
    question: Optional[str] = None,
) -> str:
    """Generate a grounded natural-language description or VQA answer using the loaded VLM."""
    describer = SLOTS["vlm"].get()
    if describer is None:
        raise ModelUnavailable("The scene description model is not ready.")
    from PIL import Image

    # OpenCV stores BGR; Hugging Face image processors expect RGB PIL Images.
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    pil.thumbnail((config.VLM_IMAGE_PX, config.VLM_IMAGE_PX))
    prompt = spatial.build_vlm_prompt(objects or [], text_lines or [], question=question)
    with SLOTS["vlm"].run_lock:
        answer = describer.describe(pil, prompt)
    return clean_description(answer)


def reset_tracker() -> None:
    """Clear live-mode temporal tracker state."""
    TRACKER.reset()


def cache_stats() -> dict:
    """Return dHash frame-cache hit/miss telemetry."""
    return CACHE.stats()


# ---- Orchestration (streaming + one-shot) -------------------------------------------------


def _cache_key(tasks: list[str], live: bool, question: Optional[str]) -> str:
    """Scope dHash cache entries by sorted task set, live flag, and normalized question."""
    return f"{','.join(sorted(tasks))}|live={int(live)}|q={(question or '').strip().lower()}"


def analyze_stream(
    data_url,
    tasks=None,
    *,
    live: bool = False,
    question: Optional[str] = None,
    bypass_cache: bool = False,
) -> Iterator[dict]:
    """Yield progressive events: meta -> objects -> text -> describe (final)."""
    tasks = [t for t in (tasks or TASKS) if t in TASKS] or list(TASKS)
    # Answering a user question always requires the VLM/description stage.
    if question and "describe" not in tasks:
        tasks.append("describe")
    timings: dict[str, int] = {}
    warnings: list[str] = []
    total_start = time.perf_counter()
    scan_id = uuid.uuid4().hex[:12]

    start = time.perf_counter()
    raw_image = decode_image(data_url)
    height, width = raw_image.shape[:2]
    timings["decode"] = _ms(start)

    # Check perceptual dHash cache (skip hashing and cache lookup in live mode)
    dhash = None if (live or bypass_cache) else spatial.compute_dhash(raw_image)
    ckey = _cache_key(tasks, live, question)
    if not live and not bypass_cache:
        cached = CACHE.get(dhash, ckey)
        if cached is not None:
            # Replay full progressive event sequence immediately so the UI needs no special path.
            cached["scan_id"] = scan_id
            cached["cache_hit"] = True
            cached["processing_ms"] = {**cached.get("processing_ms", {}), "decode": timings["decode"], "total": _ms(total_start)}
            yield {"event": "meta", "scan_id": scan_id, "tasks": tasks, "frame": cached["frame"], "cache_hit": True, "enhanced": cached.get("enhanced", False)}
            if "objects" in tasks or "describe" in tasks:
                yield {"event": "objects", "scan_id": scan_id, "objects": cached["objects"], "depth_grid": cached.get("depth_grid", []), "depth_engine": cached.get("depth_engine", "heuristic"), "events": [], "processing_ms": cached["processing_ms"]}
            if "text" in tasks:
                yield {"event": "text", "scan_id": scan_id, "text": cached["text"], "ocr_skipped": cached.get("ocr_skipped", False), "ocr_engine": cached.get("ocr_engine", ""), "processing_ms": cached["processing_ms"]}
            yield {"event": "final", **cached}
            return

    # Optional low-light CLAHE boost improves both YOLO recall & OCR accuracy in dim rooms
    image, enhanced = spatial.enhance_for_vision(raw_image) if config.LOW_LIGHT_ENHANCE else (raw_image, False)
    if not live:
        # Quality checks run on raw_image so CLAHE does not hide genuine underexposure.
        warnings.extend(image_quality(raw_image))

    yield {
        "event": "meta",
        "scan_id": scan_id,
        "tasks": tasks,
        "frame": {"w": width, "h": height},
        "cache_hit": False,
        "enhanced": enhanced,
    }

    objects: list[dict] = []
    events: list[dict] = []
    depth_grid: list[list[float]] = []
    depth_engine = "disabled"

    if "objects" in tasks or "describe" in tasks:
        start = time.perf_counter()
        try:
            objects = detect_objects(image, live=live)
            if live:
                objects, events = TRACKER.update(objects)
        except ModelUnavailable as exc:
            # Fail fast for live object-only polls; multi-task scans degrade via warnings instead.
            if tasks == ["objects"]:
                raise
            warnings.append(str(exc))
        timings["objects"] = _ms(start)

        dstart = time.perf_counter()
        # Use raw_image for depth so CLAHE noise boost does not skew Laplacian edge energy.
        depth_grid, depth_engine = compute_depth_grid(raw_image, objects, live=live)
        timings["depth"] = _ms(dstart)

        yield {
            "event": "objects",
            "scan_id": scan_id,
            "objects": objects,
            "depth_grid": depth_grid,
            "depth_engine": depth_engine,
            "events": events,
            "processing_ms": dict(timings),
        }

    # Sequential OCR -> grounded VLM eliminates PyTorch CPU thread thrashing and gives the
    # VLM verified text lines (RapidOCR finishes in ~150-400 ms on CPU, and empty scenes are gated).
    text: list[dict] = []
    ocr_skipped = False
    ocr_engine = ""
    if "text" in tasks:
        start = time.perf_counter()
        try:
            # force=True bypasses the Sobel-X OCR gate when the user explicitly requests text-only.
            text, ocr_skipped, ocr_engine = read_text(image, force=(tasks == ["text"]))
        except ModelUnavailable as exc:
            warnings.append(str(exc))
        timings["text"] = _ms(start)
        yield {
            "event": "text",
            "scan_id": scan_id,
            "text": text,
            "ocr_skipped": ocr_skipped,
            "ocr_engine": ocr_engine,
            "processing_ms": dict(timings),
        }

    description, source, model_label = "", "none", None
    if "describe" in tasks:
        start = time.perf_counter()
        vlm = SLOTS["vlm"]
        if vlm.state == "loading":
            warnings.append("The scene model is still loading, so this summary is built from detections.")
        elif vlm.state == "ready":
            try:
                # Pass raw_image to VLM to preserve natural color cues (e.g., object colors in VQA).
                description = describe_with_vlm(raw_image, objects=objects, text_lines=text, question=question)
            except Exception as exc:
                print(f"[pipeline] VLM failed: {type(exc).__name__}: {exc}")
        timings["describe"] = _ms(start)
        # Fallback hierarchy: VLM -> hazard-ranked template from YOLO detections -> explicit notice/none.
        if description:
            source, model_label = "vlm", vlm.label
        elif question:
            description = spatial.template_description(objects) or "I could not answer that yet because the description model is not ready."
            source = "template"
        else:
            description = spatial.template_description(objects)
            source = "template" if description else "none"

    timings["total"] = _ms(total_start)
    result = {
        "scan_id": scan_id,
        "tasks": tasks,
        "objects": objects,
        "events": events,
        "text": text,
        "ocr_skipped": ocr_skipped,
        "ocr_engine": ocr_engine,
        "depth_grid": depth_grid,
        "depth_engine": depth_engine,
        "description": description,
        "description_source": source,
        "description_model": model_label,
        "question": question,
        "enhanced": enhanced,
        "cache_hit": False,
        "frame": {"w": width, "h": height},
        "processing_ms": timings,
        "warnings": warnings,
    }
    # Never pollute the perceptual cache with transient live-mode object-only polls.
    if not live:
        CACHE.put(dhash, ckey, result)
    yield {"event": "final", **result}


def analyze_image(data_url, tasks=None, *, live: bool = False, question: Optional[str] = None, bypass_cache: bool = False) -> dict:
    """Synchronous one-shot wrapper returning only the final payload from analyze_stream()."""
    final = None
    for event in analyze_stream(data_url, tasks, live=live, question=question, bypass_cache=bypass_cache):
        if event.get("event") == "final":
            final = {k: v for k, v in event.items() if k != "event"}
    if final is None:
        raise ModelUnavailable("No result was produced.")
    return final
