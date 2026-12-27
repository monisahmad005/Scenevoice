"""Canned scenes for UI work without models (USE_MOCK=true). Not used in the real build."""

from __future__ import annotations

import copy
import random
import threading
import time
import uuid
from typing import Iterator, Optional

import spatial

SCENES = [
    {
        "objects": [
            {"label": "cup", "confidence": 0.92, "box": [300, 260, 120, 150]},
            {"label": "sink", "confidence": 0.84, "box": [560, 300, 300, 180]},
            {"label": "bottle", "confidence": 0.68, "box": [120, 200, 70, 220]},
        ],
        "text": [],
        "description": "A kitchen counter with a white cup next to the sink and a bottle on the left.",
    },
    {
        "objects": [
            {"label": "person", "confidence": 0.91, "box": [700, 180, 180, 380]},
            {"label": "car", "confidence": 0.86, "box": [60, 240, 290, 220]},
        ],
        "text": [{"value": "EXIT", "confidence": 0.97, "box": [430, 70, 300, 120]}],
        "description": "A green exit sign above a doorway, with a person on your right and a car close on your left.",
    },
]

_lock = threading.Lock()
_index = 0
_tracker = spatial.SceneTracker(confirm_frames=1)


def model_status() -> dict:
    return {
        "detector": {"label": "Mock YOLO11n", "model": "mock", "engine": "mock", "state": "ready", "load_ms": 0, "error": None},
        "ocr": {"label": "Mock RapidOCR", "model": "mock", "engine": "mock", "state": "ready", "load_ms": 0, "error": None},
        "depth": {"label": "Mock Depth", "model": "mock", "engine": "mock", "state": "ready", "load_ms": 0, "error": None},
        "vlm": {"label": "Mock VLM", "model": "mock", "engine": "mock", "state": "ready", "load_ms": 0, "error": None},
        "stt": {"label": "Mock STT", "model": "mock", "engine": "mock", "state": "disabled", "load_ms": 0, "error": None},
    }


def _enrich_scene(scene: dict, *, live: bool = False, question: Optional[str] = None) -> dict:
    frame_w, frame_h = 1024, 576
    objects = []
    for obj in scene["objects"]:
        pos = spatial.estimate_position(obj["label"], obj["box"], frame_w, frame_h)
        objects.append({**obj, "position": pos, "confirmed": True, "approaching": False})
    objects = spatial.rank_objects(objects)
    events = []
    if live:
        objects, events = _tracker.update(objects)
    depth_grid = spatial.estimate_depth_grid(None, objects, frame_w, frame_h, 24, 14)
    description = scene["description"]
    if question:
        description = f"Based on the scene ({question.strip()}): {scene['description']}"
    return {
        "scan_id": uuid.uuid4().hex[:12],
        "tasks": ["objects"] if live else ["objects", "text", "describe"],
        "objects": objects,
        "events": events,
        "text": copy.deepcopy(scene["text"]),
        "ocr_skipped": len(scene["text"]) == 0,
        "ocr_engine": "gated" if len(scene["text"]) == 0 else "mock",
        "depth_grid": depth_grid,
        "depth_engine": "heuristic",
        "description": description,
        "description_source": "mock",
        "description_model": "Mock",
        "question": question,
        "enhanced": False,
        "cache_hit": False,
        "frame": {"w": frame_w, "h": frame_h},
        "processing_ms": {"decode": 8, "objects": 95, "depth": 12, "text": 110, "describe": 240, "total": 465},
        "warnings": [],
    }


def reset_tracker() -> None:
    _tracker.reset()


def next_scene(*, live: bool = False, question: Optional[str] = None) -> dict:
    global _index
    if not live:
        time.sleep(random.uniform(0.15, 0.35))
    with _lock:
        scene = copy.deepcopy(SCENES[_index % len(SCENES)])
        _index += 1
    return _enrich_scene(scene, live=live, question=question)


def stream_scene(*, live: bool = False, question: Optional[str] = None) -> Iterator[dict]:
    result = next_scene(live=live, question=question)
    yield {"event": "meta", "scan_id": result["scan_id"], "tasks": result["tasks"], "frame": result["frame"], "cache_hit": False, "enhanced": False}
    if not live:
        time.sleep(0.08)
    yield {"event": "objects", "scan_id": result["scan_id"], "objects": result["objects"], "depth_grid": result["depth_grid"], "depth_engine": result["depth_engine"], "events": result["events"], "processing_ms": {"decode": 8, "objects": 95, "depth": 12}}
    if not live:
        time.sleep(0.10)
        yield {"event": "text", "scan_id": result["scan_id"], "text": result["text"], "ocr_skipped": result["ocr_skipped"], "ocr_engine": result["ocr_engine"], "processing_ms": {"decode": 8, "objects": 95, "depth": 12, "text": 110}}
        time.sleep(0.12)
    yield {"event": "final", **result}
