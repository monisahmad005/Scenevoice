"""SceneVoice backend v3.

Run from the backend folder:
    .venv\\Scripts\\activate
    uvicorn main:app --port 8000

Endpoints
    GET  /health          service + per-model engine status + cache stats
    POST /analyze         {image, tasks?, live?, question?} one-shot analysis
    POST /analyze/stream  NDJSON progressive stream (meta -> objects -> text -> final)
    POST /ask             {image, question, objects?, text?} grounded Visual Q&A
    POST /tracker/reset   clear live-mode IoU tracker state
    POST /transcribe      optional offline STT via faster-whisper (multipart audio file)
    POST /feedback        {scan_id, helpful, comment?} usability rating from the UI
    GET  /stats           response-time, cache hit rate, OCR gate, and feedback summary
    GET  /stats/export    CSV export of scans for HCI evaluation reports
"""

# Overview: FastAPI ASGI HTTP gateway exposing analysis, streaming, VQA, tracker, STT,
# feedback, and HCI evaluation export endpoints.
# Libraries: FastAPI, Pydantic, stdlib (csv, json, statistics, threading, tempfile), plus
# optional psutil (RSS memory reporting). When USE_MOCK=true, heavy ML modules (models,
# pipeline -> torch/cv2/onnx) are never imported so UI dev and unit tests stay lightweight.

from __future__ import annotations

import csv
import io
import json
import os
import statistics
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import config
import mock

if not config.USE_MOCK:
    import models
    import pipeline

STARTED = time.time()
# Serializes JSONL appends across concurrent FastAPI worker threads to prevent interleaved lines.
_log_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare log storage and kick off non-blocking model preload on server startup."""
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    if config.USE_MOCK:
        print("[startup] mock mode: returning enriched canned scenes")
    elif config.PRELOAD_MODELS:
        # Background thread keeps /health responsive immediately while weights load sequentially.
        print("[startup] loading models in the background (detector -> depth -> OCR -> VLM)")
        models.preload_in_background()
    yield


app = FastAPI(title="SceneVoice backend", version="3.0", lifespan=lifespan)

# Combine explicit CORS_ORIGINS with a localhost regex so dev servers on arbitrary ports work.
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---- Request schemas (Pydantic validation bounds protect VLM prompts and logs) -----------


class AnalyzeRequest(BaseModel):
    image: Optional[str] = Field(None, description="JPEG/PNG data URL from the browser")
    tasks: Optional[list[Literal["objects", "text", "describe"]]] = None
    live: bool = False
    question: Optional[str] = Field(None, max_length=240)
    bypass_cache: bool = False


class AskRequest(BaseModel):
    image: str = Field(..., description="JPEG/PNG data URL from the browser")
    question: str = Field(..., min_length=2, max_length=240)


class FeedbackRequest(BaseModel):
    scan_id: str = Field(..., max_length=64)
    helpful: bool
    comment: Optional[str] = Field(None, max_length=500)


# ---- Evaluation logging & system telemetry helpers ----------------------------------------


def _append_log(name: str, record: dict) -> None:
    """Thread-safely append one UTC-timestamped JSON record to logs/<name>."""
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with _log_lock:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.LOG_DIR / name, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def _read_log(name: str) -> list[dict]:
    """Read a JSONL log file, silently skipping any truncated or malformed lines."""
    path = config.LOG_DIR / name
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _log_scan(result: dict) -> None:
    """Persist non-live scan telemetry to scans.jsonl for /stats and HCI CSV export."""
    if result.get("tasks") == ["objects"]:  # live-mode polling is not logged
        return
    _append_log(
        "scans.jsonl",
        {
            "scan_id": result["scan_id"],
            "tasks": result.get("tasks"),
            "objects": [o["label"] for o in result.get("objects", [])],
            "text_lines": len(result.get("text", [])),
            "ocr_skipped": bool(result.get("ocr_skipped")),
            "ocr_engine": result.get("ocr_engine", ""),
            "depth_engine": result.get("depth_engine", ""),
            "cache_hit": bool(result.get("cache_hit")),
            "enhanced": bool(result.get("enhanced")),
            "description_source": result.get("description_source"),
            "processing_ms": result.get("processing_ms", {}),
        },
    )


def _memory_mb() -> Optional[int]:
    """Return current process RSS in MiB when psutil is installed, else None."""
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))
    except Exception:
        return None


# ---- Core API endpoints -------------------------------------------------------------------


@app.get("/")
def root():
    """Return basic service metadata and key route paths."""
    return {
        "service": "SceneVoice backend",
        "version": "3.0",
        "docs": "/docs",
        "health": "/health",
        "stats": "/stats",
        "stream": "/analyze/stream",
    }


@app.get("/health")
def health():
    """Expose liveness, uptime, RAM usage, per-model slot states, and dHash cache stats."""
    base = {
        "status": "ok",
        "version": "3.0",
        "uptime_s": int(time.time() - STARTED),
        "device": "cpu",
        "memory_mb": _memory_mb(),
    }
    if config.USE_MOCK:
        return {**base, "mode": "mock", "models": mock.model_status(), "cache": {"hits": 0, "misses": 0, "hit_rate_pct": 0}}
    return {**base, "mode": "pipeline", "models": models.status(), "cache": pipeline.cache_stats()}


@app.post("/analyze")
def analyze(request: Optional[AnalyzeRequest] = None):
    """Run synchronous one-shot analysis; maps ImageError->400 and ModelUnavailable->503."""
    request = request or AnalyzeRequest()
    if config.USE_MOCK:
        result = mock.next_scene(live=request.live, question=request.question)
    else:
        try:
            result = pipeline.analyze_image(
                request.image,
                request.tasks,
                live=request.live,
                question=request.question,
                bypass_cache=request.bypass_cache,
            )
        except pipeline.ImageError as error:
            raise HTTPException(status_code=400, detail=str(error))
        except pipeline.ModelUnavailable as error:
            raise HTTPException(status_code=503, detail=f"{error} Please try again in a few seconds.")
    _log_scan(result)
    return result


@app.post("/analyze/stream")
def analyze_stream(request: AnalyzeRequest):
    """Stream newline-delimited JSON (meta -> objects -> text -> final) for early audio alerts."""
    def generate():
        try:
            iterator = (
                mock.stream_scene(live=request.live, question=request.question)
                if config.USE_MOCK
                else pipeline.analyze_stream(
                    request.image,
                    request.tasks,
                    live=request.live,
                    question=request.question,
                    bypass_cache=request.bypass_cache,
                )
            )
            for payload in iterator:
                if payload.get("event") == "final":
                    _log_scan(payload)
                # Compact separators minimize wire size per streamed event.
                yield json.dumps(payload, separators=(",", ":")) + "\n"
        except Exception as error:
            # HTTP headers are already sent once streaming starts, so errors emit an NDJSON event.
            status_code = 400 if (not config.USE_MOCK and isinstance(error, pipeline.ImageError)) else 503
            yield json.dumps({"event": "error", "status": status_code, "detail": str(error)}) + "\n"

    # Disable proxy buffering (X-Accel-Buffering) and caching so each stage flushes immediately.
    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/ask")
def ask(request: AskRequest):
    """Run grounded Visual Q&A; executes objects + OCR server-side to ground the VLM prompt."""
    # Note: AskRequest accepts only image + question (detection/OCR always run fresh/from cache here).
    if config.USE_MOCK:
        return mock.next_scene(question=request.question)
    try:
        result = pipeline.analyze_image(request.image, ["objects", "text", "describe"], question=request.question)
    except pipeline.ImageError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except pipeline.ModelUnavailable as error:
        raise HTTPException(status_code=503, detail=f"{error} Please try again in a few seconds.")
    _log_scan(result)
    return result


@app.post("/tracker/reset")
def tracker_reset():
    """Clear live-mode SceneTracker tracks and IDs (e.g., when restarting camera capture)."""
    if config.USE_MOCK:
        mock.reset_tracker()
    else:
        pipeline.reset_tracker()
    return {"ok": True}


@app.post("/transcribe")
async def transcribe(request: Request):
    """Optional offline STT endpoint powered by faster-whisper (tiny.en INT8).

    Accepts raw audio bytes (e.g. audio/webm, audio/wav, audio/ogg) so no extra
    python-multipart dependency is required at server startup.
    """
    if config.USE_MOCK:
        return {"text": "describe", "engine": "mock"}
    if not config.STT_ENABLED:
        raise HTTPException(status_code=503, detail="Offline speech-to-text is disabled in config.")
    # STT is skipped during startup preload; wait up to 45 s on first voice request.
    slot = models.SLOTS.get("stt")
    model = slot.get(wait_s=45) if slot else None
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Offline STT (faster-whisper) is not installed. Use Chrome/Edge Web Speech or install faster-whisper.",
        )
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    ctype = (request.headers.get("content-type") or "").lower()
    suffix = ".wav" if "wav" in ctype else ".ogg" if "ogg" in ctype else ".mp3" if "mpeg" in ctype or "mp3" in ctype else ".webm"
    tmp_path = None
    try:
        # faster-whisper decodes via file path/PyAV; always unlink the temp file in finally.
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(data)
            tmp_path = handle.name
        started = time.perf_counter()
        # beam_size=1 (greedy) + vad_filter=True (skip silence) keep CPU transcription fast.
        with slot.run_lock:
            segments, _ = model.transcribe(tmp_path, beam_size=1, vad_filter=True, language="en")
            transcript = " ".join(seg.text.strip() for seg in segments).strip()
        return {
            "text": transcript,
            "engine": slot.engine,
            "processing_ms": int((time.perf_counter() - started) * 1000),
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ---- HCI evaluation & reporting endpoints -------------------------------------------------


@app.post("/feedback")
def feedback(request: FeedbackRequest):
    """Record a thumbs-up/down usability rating keyed by scan_id in feedback.jsonl."""
    _append_log("feedback.jsonl", request.model_dump())
    return {"ok": True}


def _summary(values: list[int]) -> Optional[dict]:
    """Compute mean, median, and nearest-rank p95 latency (CPU times are right-skewed)."""
    if not values:
        return None
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    return {"mean": round(statistics.fmean(values)), "median": round(statistics.median(values)), "p95": p95}


@app.get("/stats")
def stats():
    """Aggregate cache hit rate, OCR gate savings, CLAHE usage, stage latencies, and feedback."""
    scans = _read_log("scans.jsonl")
    ratings: dict[str, bool] = {}
    for row in _read_log("feedback.jsonl"):
        ratings[row.get("scan_id")] = bool(row.get("helpful"))  # last rating per scan wins
    stages = {}
    for stage in ("decode", "objects", "depth", "text", "describe", "total"):
        stages[stage] = _summary([s["processing_ms"][stage] for s in scans if stage in s.get("processing_ms", {})])
    sources: dict[str, int] = {}
    for s in scans:
        sources[s.get("description_source", "none")] = sources.get(s.get("description_source", "none"), 0) + 1
    cache_hits = sum(1 for s in scans if s.get("cache_hit"))
    ocr_skipped = sum(1 for s in scans if s.get("ocr_skipped"))
    enhanced = sum(1 for s in scans if s.get("enhanced"))
    helpful = sum(ratings.values())
    return {
        "scans": len(scans),
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / len(scans), 3) if scans else 0.0,
        "ocr_skipped": ocr_skipped,
        "low_light_enhanced": enhanced,
        "processing_ms": stages,
        "description_sources": sources,
        "feedback": {
            "rated": len(ratings),
            "helpful": helpful,
            "helpful_rate": round(helpful / len(ratings), 3) if ratings else None,
        },
    }


@app.get("/stats/export")
def stats_export():
    """Export joined scan telemetry and usability ratings as a downloadable HCI report CSV."""
    scans = _read_log("scans.jsonl")
    ratings = {row.get("scan_id"): bool(row.get("helpful")) for row in _read_log("feedback.jsonl")}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "ts",
            "scan_id",
            "decode_ms",
            "objects_ms",
            "depth_ms",
            "text_ms",
            "describe_ms",
            "total_ms",
            "object_count",
            "text_lines",
            "ocr_skipped",
            "ocr_engine",
            "depth_engine",
            "cache_hit",
            "enhanced",
            "description_source",
            "helpful",
        ]
    )
    for row in scans:
        pm = row.get("processing_ms", {})
        writer.writerow(
            [
                row.get("ts", ""),
                row.get("scan_id", ""),
                pm.get("decode", ""),
                pm.get("objects", ""),
                pm.get("depth", ""),
                pm.get("text", ""),
                pm.get("describe", ""),
                pm.get("total", ""),
                len(row.get("objects", [])),
                row.get("text_lines", 0),
                row.get("ocr_skipped", False),
                row.get("ocr_engine", ""),
                row.get("depth_engine", ""),
                row.get("cache_hit", False),
                row.get("enhanced", False),
                row.get("description_source", ""),
                ratings.get(row.get("scan_id"), ""),
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="scenevoice-evaluation.csv"'},
    )
