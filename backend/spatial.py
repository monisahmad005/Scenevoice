"""Spatial geometry, per-class thresholds, IoU tracking, perceptual caching, OCR cleanup,
low-light enhancement, fast text-region gating, and proximity/depth field estimation.

Designed so pure-logic functions work with stdlib alone (easy to unit test) while
OpenCV/NumPy acceleration kicks in automatically for image operations.
"""

# Overview: Core geometry, heuristic, tracking, caching, and text-grounding library.
# Role: Supplies pure math/logic (stdlib-only for unit tests) plus optional OpenCV/NumPy
# image processing (dHash, LAB CLAHE, Sobel-X OCR gate, Laplacian/box proximity heatmap).

from __future__ import annotations

import copy
import math
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

# Optional image libraries degrade gracefully to None so pure-logic tests run without cv2/numpy.
try:
    import cv2
except ImportError:  # pragma: no cover - optional during pure-logic tests
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional during pure-logic tests
    np = None


# ---- Class priorities, hazards, and real-world height priors (meters) ---------------------

# Safety-critical classes: bypass multi-frame wait when close & confident, trigger approaching
# and departure alerts, and receive a ranking boost over benign clutter.
HAZARDS = frozenset({"car", "bus", "truck", "motorcycle", "bicycle", "train", "fire hydrant"})

# Base semantic urgency weights (10 = heavy vehicles, 8 = person, 3 = small tabletop items).
# Combined with metric proximity and confidence in relevance_score().
PRIORITY: dict[str, int] = {
    "car": 10,
    "bus": 10,
    "truck": 10,
    "motorcycle": 10,
    "train": 10,
    "bicycle": 9,
    "person": 8,
    "dog": 7,
    "horse": 7,
    "traffic light": 7,
    "stop sign": 7,
    "fire hydrant": 6,
    "chair": 5,
    "bench": 5,
    "dining table": 4,
    "couch": 4,
    "potted plant": 4,
    "door": 6,
    "stairs": 9,
    "backpack": 4,
    "suitcase": 5,
    "cell phone": 4,
    "cup": 3,
    "bottle": 3,
    "laptop": 3,
}

# Approximate vertical heights (meters) for common COCO classes, used with a ~60 deg
# vertical FOV pinhole assumption to estimate distance much more accurately than box area.
# (estimate_position() specifically uses focal_frac=0.90, corresponding to ~58 deg vertical FOV.)
REAL_HEIGHT_M: dict[str, float] = {
    "person": 1.68,
    "car": 1.50,
    "bus": 3.00,
    "truck": 2.80,
    "motorcycle": 1.15,
    "bicycle": 1.05,
    "train": 3.40,
    "dog": 0.55,
    "cat": 0.30,
    "chair": 0.85,
    "couch": 0.85,
    "bench": 0.80,
    "dining table": 0.76,
    "bed": 0.65,
    "stop sign": 2.10,
    "traffic light": 0.90,
    "fire hydrant": 0.75,
    "potted plant": 0.70,
    "backpack": 0.45,
    "suitcase": 0.65,
    "bottle": 0.24,
    "cup": 0.11,
    "wine glass": 0.20,
    "laptop": 0.24,
    "cell phone": 0.15,
    "book": 0.24,
    "tv": 0.60,
    "refrigerator": 1.75,
    "sink": 0.85,
    "toilet": 0.78,
    "microwave": 0.32,
    "door": 2.05,
}

# Per-class confidence delta relative to YOLO_CONF.
# Lower threshold for critical hazards so low-light vehicles/people aren't missed;
# higher threshold for common noisy indoor false positives.
# Negative values (-0.04..-0.07) trade slight precision for safety recall; positive values
# (+0.08..+0.12) suppress frequent COCO clutter/misclassifications in indoor scenes.
CONF_DELTA: dict[str, float] = {
    "car": -0.07,
    "bus": -0.07,
    "truck": -0.07,
    "motorcycle": -0.06,
    "bicycle": -0.06,
    "train": -0.07,
    "person": -0.06,
    "stop sign": -0.05,
    "traffic light": -0.04,
    "dog": -0.04,
    "remote": 0.12,
    "book": 0.10,
    "vase": 0.10,
    "clock": 0.08,
    "teddy bear": 0.10,
    "tie": 0.12,
    "toothbrush": 0.12,
    "tv": 0.08,
    "surfboard": 0.12,
}

IRREGULAR_PLURALS = {
    "person": "people",
    "knife": "knives",
    "mouse": "mice",
    "sheep": "sheep",
    "bus": "buses",
    "bench": "benches",
    "couch": "couches",
    "glass": "glasses",
    "wine glass": "wine glasses",
    "toothbrush": "toothbrushes",
}


def class_threshold(label: str, base_conf: float = 0.35) -> float:
    """Return effective confidence cutoff for a class, clamped to [0.20, 0.75]."""
    return max(0.20, min(0.75, round(base_conf + CONF_DELTA.get(label, 0.0), 3)))


def with_article(label: str) -> str:
    """Prefix a singular noun with 'a' or 'an' using a lightweight initial-vowel check."""
    if not label:
        return "an object"
    return ("an " if label[0].lower() in "aeiou" else "a ") + label


def pluralize(label: str, count: int) -> str:
    """Format spoken count + noun using irregular overrides and basic English plural rules."""
    if count == 1:
        return with_article(label)
    if label in IRREGULAR_PLURALS:
        return f"{count} {IRREGULAR_PLURALS[label]}"
    if re.search(r"(s|x|z|ch|sh)$", label):
        return f"{count} {label}es"
    if re.search(r"[^aeiou]y$", label):
        return f"{count} {label[:-1]}ies"
    return f"{count} {label}s"


# ---- Distance, clock-face direction, and spatial phrase -----------------------------------


def clock_direction(cx_norm: float) -> str:
    """Map normalized horizontal center [0..1] onto a natural clock-face direction."""
    # Wider central cone [0.38..0.62] prevents minor jitter around dead-center from toggling directions.
    if cx_norm < 0.20:
        return "10 o'clock"
    if cx_norm < 0.38:
        return "11 o'clock"
    if cx_norm <= 0.62:
        return "12 o'clock"
    if cx_norm <= 0.80:
        return "1 o'clock"
    return "2 o'clock"


def estimate_position(label: str, box: list[float] | tuple[float, ...], width: int, height: int) -> dict[str, Any]:
    """Class-aware pinhole + ground-plane distance estimator."""
    x, y, w, h = (float(v) for v in box)
    safe_w = max(1.0, float(width))
    safe_h = max(1.0, float(height))
    cx = (x + w / 2.0) / safe_w
    # Normalized bottom edge y2 in [0..1]; higher y2 sits lower in the image (closer on ground plane).
    y2 = min(1.0, max(0.0, (y + h) / safe_h))
    h_frac = max(0.02, min(1.0, h / safe_h))
    area = max(0.0, (w * h) / (safe_w * safe_h))

    horizontal = "left" if cx < 0.36 else "right" if cx > 0.64 else "center"
    clock = clock_direction(cx)

    # Pinhole camera estimate assuming ~58 deg vertical FOV (focal_px ~= 0.90 * height)
    # Derivation: Z = (H_real * f_px) / h_px = (H_real * f_frac) / h_frac,
    # where f_frac = 0.5 / tan(58 deg / 2) ~= 0.902.
    focal_frac = 0.90
    real_h = REAL_HEIGHT_M.get(label)
    if real_h is not None:
        # Objects clipped at bottom or top edge are closer than raw box height implies
        pinhole_m = (real_h * focal_frac) / h_frac
        if y2 > 0.97 or y <= 2:
            pinhole_m *= 0.82
        # Ground-plane cue gently pulls very low boxes closer and high boxes slightly back
        ground_m = 0.85 + (1.0 - y2) * 7.5
        # Blend ground-plane only for floor-standing/tall classes (>=0.45 m); tabletop items like
        # cups/phones use pure pinhole because vertical image position reflects table height, not floor depth.
        distance_m = 0.72 * pinhole_m + 0.28 * ground_m if real_h >= 0.45 else pinhole_m
    else:
        # Fallback for unknown classes combines area and vertical base position
        # Apparent area shrinks with Z^2, so distance scales inversely with sqrt(area).
        area_m = 1.15 / math.sqrt(max(area, 0.004))
        ground_m = 0.9 + (1.0 - y2) * 7.0
        distance_m = 0.55 * area_m + 0.45 * ground_m

    # Clamp to [0.4, 18.0] m and quantize into speech-friendly proximity bands.
    distance_m = round(max(0.4, min(18.0, distance_m)), 1)
    if distance_m < 2.0:
        distance = "close"
    elif distance_m < 5.0:
        distance = "nearby"
    else:
        distance = "far"

    return {
        "horizontal": horizontal,
        "distance": distance,
        "distance_m": distance_m,
        "clock": clock,
        "cx": round(cx, 3),
        "cy": round((y + h / 2.0) / safe_h, 3),
    }


def position_phrase(pos: dict[str, Any], include_meters: bool = True) -> str:
    """Convert structured position fields into concise, natural spoken English."""
    side = "straight ahead" if pos.get("horizontal") == "center" else f"on your {pos.get('horizontal', 'center')}"
    dist_m = pos.get("distance_m")
    dist_label = pos.get("distance")
    if include_meters and isinstance(dist_m, (int, float)):
        if dist_label == "close":
            return f"{side}, close ({dist_m:.1f} m)"
        if dist_label == "far":
            return f"{side}, about {round(dist_m)} m away"
        return f"{side}, about {dist_m:.1f} m"
    if dist_label == "close":
        return f"{side}, close to you"
    if dist_label == "far":
        return f"{side}, further away"
    return side


def relevance_score(obj: dict[str, Any]) -> float:
    """Composite urgency score = semantic PRIORITY + proximity [0..8] + approach boost + confidence."""
    pos = obj.get("position") or {}
    dist_m = pos.get("distance_m")
    if isinstance(dist_m, (int, float)):
        prox = max(0.0, 8.0 - min(dist_m, 8.0))
    else:
        prox = {"close": 6.0, "nearby": 3.0, "far": 0.0}.get(pos.get("distance"), 2.0)
    hazard_boost = 4.0 if obj.get("approaching") and obj.get("label") in HAZARDS else (2.0 if obj.get("approaching") else 0.0)
    return PRIORITY.get(obj.get("label", ""), 2) + prox + hazard_boost + float(obj.get("confidence", 0.0))


def rank_objects(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort detections from highest safety/proximity urgency to lowest."""
    return sorted(objects, key=relevance_score, reverse=True)


# ---- Multi-object IoU Tracker with temporal consensus & approach detection ----------------


def box_iou(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    """Compute Intersection-over-Union for [x, y, w, h] boxes (1e-6 prevents /0)."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, aw * ah + bw * bh - inter)
    return inter / union


@dataclass
class _Track:
    """Internal per-object state holding EMA-smoothed metrics, posture baseline, and alert cooldowns."""

    track_id: int
    label: str
    box: list[float]
    confidence: float
    distance_m: float
    hits: int
    last_ts: float
    prev_distance_m: float
    horizontal: str = "center"
    baseline_h: float = 0.0
    activity: str = "stationary"
    approaching: bool = False
    vx: float = 0.0
    vy: float = 0.0
    announced: bool = False
    # Initialized far in the past so the first eligible movement/zone event never hits cooldown.
    last_move_event_ts: float = -999.0
    missed: int = 0


def _infer_box_activity(label: str, box: list[float], baseline_h: float, vx: float, vy: float, approaching: bool, moving_away: bool) -> str:
    """Estimate coarse human/object activity purely from box trajectory & aspect ratio."""
    bw, bh = max(1.0, float(box[2])), max(1.0, float(box[3]))
    aspect = bw / bh
    if approaching:
        return "approaching"
    if moving_away:
        return "moving_away"
    # Posture heuristics for people: wide box (w/h >= 1.35) suggests fallen/lying; >=28% height drop suggests crouch/sit.
    if label == "person":
        if aspect >= 1.35:
            return "lying_down"
        if baseline_h > 0 and bh < baseline_h * 0.72 and aspect >= 0.65:
            return "bending_or_sitting"
    # Lateral/vertical motion thresholds (px/s) suppress jitter from minor bounding-box wobble.
    if abs(vx) >= 38.0:
        return "moving_right" if vx > 0 else "moving_left"
    if abs(vy) >= 34.0:
        return "moving_down" if vy > 0 else "moving_up"
    return "stationary"


def _center_dist(a: list[float], b: list[float]) -> float:
    """Euclidean distance (px) between the centroids of two [x, y, w, h] boxes."""
    acx, acy = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bcx, bcy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    return math.hypot(acx - bcx, acy - bcy)


class SceneTracker:
    """Greedy-IoU + centroid-fallback tracker that suppresses single-frame flicker
    and emits continuous movement, zone-crossing, activity, approach, and departure events."""

    def __init__(self, iou_threshold: float = 0.25, confirm_frames: int = 2, max_age_s: float = 4.0):
        self.iou_threshold = iou_threshold
        self.confirm_frames = max(1, confirm_frames)
        self.max_age_s = max_age_s
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}
        # Protects track dictionary during concurrent HTTP /analyze and /tracker/reset calls.
        self._lock = threading.Lock()

    def reset(self) -> None:
        """Drop all active tracks and restart track ID numbering under _lock."""
        with self._lock:
            self._tracks.clear()
            self._next_id = 1

    def update(self, objects: list[dict[str, Any]], now: Optional[float] = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Update tracker with detections for one live frame.

        Returns (enriched_objects, events) containing:
          - "new": newly confirmed object/person
          - "approaching": getting closer rapidly
          - "zone_change": moved between left / center / right
          - "activity": posture drop, lateral walk, or receding
          - "departed": previously announced high-priority object left view
        """
        ts = time.monotonic() if now is None else now
        events: list[dict[str, Any]] = []
        enriched: list[dict[str, Any]] = []

        with self._lock:
            # Drop stale tracks and announce departures for tracked people/hazards
            stale = [tid for tid, t in self._tracks.items() if ts - t.last_ts > self.max_age_s]
            for tid in stale:
                t = self._tracks.pop(tid)
                if t.announced and (t.label in HAZARDS or t.label == "person"):
                    events.append(
                        {
                            "type": "departed",
                            "label": t.label,
                            "track_id": t.track_id,
                            "distance_m": t.distance_m,
                            "position": {"horizontal": t.horizontal, "distance_m": t.distance_m},
                        }
                    )

            unmatched_tracks = set(self._tracks.keys())
            for obj in objects:
                label = obj["label"]
                box = [float(v) for v in obj["box"]]
                conf = float(obj["confidence"])
                pos = obj.get("position") or {}
                dist_m = float(pos.get("distance_m", 3.5))
                horiz = pos.get("horizontal", "center")

                # Match by IoU first, then centroid distance fallback for fast lateral movement
                best_tid = None
                best_score = -1.0
                for tid in unmatched_tracks:
                    t = self._tracks[tid]
                    if t.label != label:
                        continue
                    iou = box_iou(t.box, box)
                    # IoU scores live in [1.0+thresh, 2.0], so any valid IoU match always beats
                    # centroid-distance fallback scores (which live in (0.08, 1.0]).
                    if iou >= self.iou_threshold:
                        score = 1.0 + iou
                    else:
                        max_ref = max(t.box[2], t.box[3], box[2], box[3], 80.0)
                        cd = _center_dist(t.box, box)
                        if cd <= max_ref * 1.15:
                            score = 1.0 - (cd / (max_ref * 1.25))
                        else:
                            continue
                    if score > best_score:
                        best_score = score
                        best_tid = tid

                if best_tid is not None:
                    t = self._tracks[best_tid]
                    unmatched_tracks.remove(best_tid)
                    dt = max(0.1, ts - t.last_ts)
                    old_cx = t.box[0] + t.box[2] / 2.0
                    old_cy = t.box[1] + t.box[3] / 2.0
                    new_cx = box[0] + box[2] / 2.0
                    new_cy = box[1] + box[3] / 2.0
                    # Exponential moving average (60% new, 40% prior) smooths distance/confidence jitter.
                    alpha = 0.60
                    t.vx = round((new_cx - old_cx) / dt, 1)
                    t.vy = round((new_cy - old_cy) / dt, 1)
                    old_horiz = t.horizontal
                    t.horizontal = horiz
                    t.prev_distance_m = t.distance_m
                    t.distance_m = round(alpha * dist_m + (1.0 - alpha) * t.distance_m, 1)
                    t.confidence = round(alpha * conf + (1.0 - alpha) * t.confidence, 3)
                    t.box = [round(v, 1) for v in box]
                    t.hits += 1
                    t.missed = 0
                    t.last_ts = ts
                    # Track standing height asymmetrically: rise immediately, decay slowly (4%/frame)
                    # so crouching or sitting does not quickly overwrite the upright baseline.
                    if box[3] > t.baseline_h:
                        t.baseline_h = box[3]
                    else:
                        t.baseline_h = 0.96 * t.baseline_h + 0.04 * box[3]

                    delta_d = t.distance_m - t.prev_distance_m
                    speed_approach = -delta_d / dt
                    was_approaching = t.approaching
                    # Flag approaching on fast closure (>=0.40 m/s) or a sharp >=0.50 m step inside 4.8 m.
                    t.approaching = speed_approach >= 0.40 or (delta_d <= -0.50 and t.distance_m < 4.8)
                    moving_away = (-speed_approach) >= 0.45 or delta_d >= 0.65

                    old_activity = t.activity
                    t.activity = _infer_box_activity(label, t.box, t.baseline_h, t.vx, t.vy, t.approaching, moving_away)

                    # Priority alert ordering: approaching (no cooldown), zone_change (1.8 s cooldown),
                    # activity change (2.0 s cooldown, bypassed immediately for lying_down).
                    if t.approaching and not was_approaching and (label in HAZARDS or label == "person"):
                        t.last_move_event_ts = ts
                        events.append(
                            {
                                "type": "approaching",
                                "label": label,
                                "track_id": t.track_id,
                                "distance_m": t.distance_m,
                                "activity": "approaching",
                                "position": {**pos, "horizontal": horiz, "distance_m": t.distance_m},
                            }
                        )
                    elif t.announced and horiz != old_horiz and ts - t.last_move_event_ts >= 1.8:
                        t.last_move_event_ts = ts
                        events.append(
                            {
                                "type": "zone_change",
                                "label": label,
                                "track_id": t.track_id,
                                "from": old_horiz,
                                "to": horiz,
                                "distance_m": t.distance_m,
                                "activity": t.activity,
                                "position": {**pos, "horizontal": horiz, "distance_m": t.distance_m},
                            }
                        )
                    elif (
                        t.announced
                        and t.activity != old_activity
                        and t.activity != "stationary"
                        and (label == "person" or label in HAZARDS)
                        and (t.activity == "lying_down" or ts - t.last_move_event_ts >= 2.0)
                    ):
                        t.last_move_event_ts = ts
                        events.append(
                            {
                                "type": "activity",
                                "label": label,
                                "track_id": t.track_id,
                                "activity": t.activity,
                                "distance_m": t.distance_m,
                                "position": {**pos, "horizontal": horiz, "distance_m": t.distance_m},
                            }
                        )
                else:
                    tid = self._next_id
                    self._next_id += 1
                    t = _Track(
                        track_id=tid,
                        label=label,
                        box=[round(v, 1) for v in box],
                        confidence=round(conf, 3),
                        distance_m=dist_m,
                        hits=1,
                        last_ts=ts,
                        prev_distance_m=dist_m,
                        horizontal=horiz,
                        baseline_h=box[3],
                    )
                    self._tracks[tid] = t

                # Safety bypass: close (<3.5 m), confident (>=0.50) hazards confirm on frame 1 even if confirm_frames > 1.
                immediate_hazard = label in HAZARDS and conf >= 0.50 and t.distance_m < 3.5
                confirmed = t.hits >= self.confirm_frames or immediate_hazard
                if confirmed and not t.announced:
                    t.announced = True
                    events.append(
                        {
                            "type": "new",
                            "label": label,
                            "track_id": t.track_id,
                            "distance_m": t.distance_m,
                            "activity": t.activity,
                            "position": {**pos, "horizontal": horiz, "distance_m": t.distance_m},
                        }
                    )

                new_pos = dict(pos)
                new_pos["distance_m"] = t.distance_m
                new_pos["distance"] = "close" if t.distance_m < 2.0 else "nearby" if t.distance_m < 5.0 else "far"
                enriched.append(
                    {
                        **obj,
                        "confidence": t.confidence,
                        "position": new_pos,
                        "track_id": t.track_id,
                        "hits": t.hits,
                        "confirmed": confirmed,
                        "approaching": t.approaching,
                        "activity": t.activity,
                        "velocity": {"vx": t.vx, "vy": t.vy},
                    }
                )

            for tid in unmatched_tracks:
                self._tracks[tid].missed += 1

        return rank_objects(enriched), events


# ---- Perceptual dHash Frame Cache --------------------------------------------------------


def compute_dhash(image: Any) -> Optional[int]:
    """Compute a 64-bit difference hash for near-duplicate frame detection."""
    if cv2 is None or np is None or image is None:
        return None
    # Downsample to 9x8 grayscale so adjacent horizontal comparisons (8x8 = 64 bits) capture
    # coarse luminance gradients while staying robust to slight noise or exposure drift.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Count differing bit positions between two perceptual hashes via XOR + popcount."""
    return (a ^ b).bit_count()


class FrameCache:
    """Thread-safe TTL cache keyed by perceptual hash + task tuple + question."""

    def __init__(self, ttl_s: float = 12.0, max_hamming: int = 4, max_entries: int = 24):
        self.ttl_s = ttl_s
        self.max_hamming = max_hamming
        self.max_entries = max_entries
        self._entries: list[tuple[float, int, str, dict[str, Any]]] = []
        # Guards entry eviction, lookup, and hit/miss counters across concurrent requests.
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, dhash: Optional[int], key: str, now: Optional[float] = None) -> Optional[dict[str, Any]]:
        """Return a deep copy of the newest non-expired match within max_hamming bits, else None."""
        if dhash is None:
            return None
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._entries = [e for e in self._entries if ts - e[0] <= self.ttl_s]
            # Search newest-first; deepcopy prevents downstream mutations from corrupting cached data.
            for entry_ts, entry_hash, entry_key, payload in reversed(self._entries):
                if entry_key == key and hamming_distance(entry_hash, dhash) <= self.max_hamming:
                    self.hits += 1
                    return copy.deepcopy(payload)
            self.misses += 1
            return None

    def put(self, dhash: Optional[int], key: str, payload: dict[str, Any], now: Optional[float] = None) -> None:
        """Store a deep copy of payload, evicting the oldest entries past max_entries."""
        if dhash is None:
            return
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._entries.append((ts, dhash, key, copy.deepcopy(payload)))
            if len(self._entries) > self.max_entries:
                self._entries = self._entries[-self.max_entries :]

    def stats(self) -> dict[str, int]:
        """Return cache hit/miss counts and integer hit-rate percentage for /health."""
        with self._lock:
            total = self.hits + self.misses
            return {
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate_pct": round(100 * self.hits / total) if total else 0,
            }


# ---- Fast Image Enhancement, Text Gating & Proximity Depth Grid ---------------------------


def enhance_for_vision(image: Any, dark_threshold: float = 65.0) -> tuple[Any, bool]:
    """Apply lightweight LAB-space CLAHE contrast boost only on dark/low-contrast frames."""
    if cv2 is None or np is None or image is None:
        return image, False
    # Operate only on luminance (L) in LAB space so color channels (a, b) stay natural without tint shift.
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    mean_l = float(l_channel.mean())
    if mean_l >= dark_threshold:
        return image, False
    # clipLimit=2.2 caps noise amplification while 8x8 tiles boost local shadows without washout.
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    boosted_l = clahe.apply(l_channel)
    # Gentle gamma lift for very dark indoor frames
    if mean_l < 42.0:
        # Precomputed 256-entry LUT applies gamma=0.72 (<1 brightens dark tones) in constant time.
        lut = np.array([min(255, int(((i / 255.0) ** 0.72) * 255.0)) for i in range(256)], dtype=np.uint8)
        boosted_l = cv2.LUT(boosted_l, lut)
    merged = cv2.merge((boosted_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True


def has_text_candidates(image: Any) -> bool:
    """Cheap (~5-12 ms) morphological stroke detector that skips slow OCR on blank scenes."""
    if cv2 is None or np is None or image is None:
        return True
    h, w = image.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Horizontal text creates strong vertical stroke gradients (Sobel X)
    # Otsu binarizes adaptively; (11, 3) closing fuses adjacent vertical strokes into word blobs.
    grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    abs_grad = cv2.convertScaleAbs(grad_x)
    _, thresh = cv2.threshold(abs_grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Require >=2 plausible text-like blobs (size, aspect 1.1..18, area 0.1%..35%) to open OCR gate.
    hits = 0
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw < 18 or ch < 7:
            continue
        aspect = cw / max(1, ch)
        area_ratio = (cw * ch) / float(small.shape[0] * small.shape[1])
        if 1.1 <= aspect <= 18.0 and 0.001 <= area_ratio <= 0.35:
            hits += 1
            if hits >= 2:
                return True
    return False


def estimate_depth_grid(
    image: Any,
    objects: list[dict[str, Any]],
    frame_w: int,
    frame_h: int,
    grid_w: int = 24,
    grid_h: int = 14,
) -> list[list[float]]:
    """Produce a compact [grid_h][grid_w] normalized proximity map (1.0 = closest, 0.0 = far).

    Fuses three CPU-cheap cues so the CG depth heatmap works out of the box in <15 ms:
      1. Ground-plane vertical perspective prior (lower rows are generally closer)
      2. High-frequency edge/texture energy (close surfaces show sharper contrast)
      3. Detected object masks weighted by inverse estimated distance_m
    """
    if np is None:
        # Pure Python fallback for unit tests / mock environments
        grid = [[0.0 for _ in range(grid_w)] for _ in range(grid_h)]
        for r in range(grid_h):
            base = (r / max(1, grid_h - 1)) ** 1.7 * 0.32
            for c in range(grid_w):
                grid[r][c] = round(base, 3)
        for obj in objects:
            x, y, bw, bh = obj["box"]
            dist_m = float((obj.get("position") or {}).get("distance_m", 3.5))
            strength = max(0.25, min(1.0, 1.8 / max(0.8, dist_m)))
            c0 = max(0, int((x / max(1, frame_w)) * grid_w))
            c1 = min(grid_w, max(c0 + 1, math.ceil(((x + bw) / max(1, frame_w)) * grid_w)))
            r0 = max(0, int((y / max(1, frame_h)) * grid_h))
            r1 = min(grid_h, max(r0 + 1, math.ceil(((y + bh) / max(1, frame_h)) * grid_h)))
            for r in range(r0, r1):
                for c in range(c0, c1):
                    if strength > grid[r][c]:
                        grid[r][c] = round(strength, 3)
        return grid

    # Ground-plane vertical prior
    # Power curve (y**1.65) concentrates near-field warmth along the lower rows of the frame.
    ys = np.linspace(0.0, 1.0, grid_h, dtype=np.float32).reshape(grid_h, 1)
    field = np.broadcast_to((ys ** 1.65) * 0.36, (grid_h, grid_w)).copy()

    # Edge/texture cue from grayscale Laplacian energy
    if cv2 is not None and image is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        small = cv2.resize(gray, (grid_w * 4, grid_h * 4), interpolation=cv2.INTER_AREA)
        lap = np.abs(cv2.Laplacian(small, cv2.CV_32F, ksize=3))
        energy = cv2.resize(lap, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        # Normalize by 95th percentile so a single high-contrast corner cannot flatten the map.
        p95 = float(np.percentile(energy, 95)) or 1.0
        norm_energy = np.clip(energy / p95, 0.0, 1.0)
        field = np.clip(field + norm_energy * 0.24, 0.0, 1.0)

    # Object proximity stamping with soft Gaussian-like feather
    for obj in objects:
        x, y, bw, bh = obj["box"]
        dist_m = float((obj.get("position") or {}).get("distance_m", 3.5))
        strength = float(max(0.28, min(1.0, 2.0 / max(0.85, dist_m))))
        c0 = max(0, int((x / max(1, frame_w)) * grid_w))
        c1 = min(grid_w, max(c0 + 1, math.ceil(((x + bw) / max(1, frame_w)) * grid_w)))
        r0 = max(0, int((y / max(1, frame_h)) * grid_h))
        r1 = min(grid_h, max(r0 + 1, math.ceil(((y + bh) / max(1, frame_h)) * grid_h)))
        # Elementwise max ensures closer foreground boxes override background cells cleanly.
        field[r0:r1, c0:c1] = np.maximum(field[r0:r1, c0:c1], strength)

    if cv2 is not None:
        field = cv2.GaussianBlur(field, (3, 3), 0.75)

    return [[round(float(v), 3) for v in row] for row in np.clip(field, 0.0, 1.0)]


# ---- OCR cleanup, grounded descriptions, and VLM prompt builder ---------------------------


def clean_ocr_lines(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove punctuation-only noise and duplicate/substring OCR fragments."""
    cleaned: list[dict[str, Any]] = []
    seen_norm: list[str] = []
    for item in lines:
        raw = re.sub(r"\s+", " ", str(item.get("value", ""))).strip()
        # Drop lines with fewer than 2 alphanumeric characters
        if sum(ch.isalnum() for ch in raw) < 2:
            continue
        norm = re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()
        if not norm:
            continue
        # Suppress exact repeats and partial box fragments (>=4 chars) already inside an earlier line.
        if any(norm == prev or (len(norm) >= 4 and norm in prev) for prev in seen_norm):
            continue
        seen_norm.append(norm)
        cleaned.append({**item, "value": raw})
    return cleaned


def template_description(objects: list[dict[str, Any]]) -> str:
    """Grounded fallback sorted by hazard relevance and proximity (not just count)."""
    if not objects:
        return ""
    ranked = rank_objects(objects)
    # Group by label while preserving highest-relevance order
    groups: dict[str, list[dict[str, Any]]] = {}
    for obj in ranked:
        groups.setdefault(obj["label"], []).append(obj)
    # Speak at most top 3 class groups, reporting distance to the closest instance of each.
    parts = []
    for label, items in list(groups.items())[:3]:
        closest = min(items, key=lambda o: float((o.get("position") or {}).get("distance_m", 99.0)))
        phrase = position_phrase(closest.get("position") or {}, include_meters=True)
        lead = f"{pluralize(label, len(items))} {phrase}"
        if closest.get("approaching"):
            lead = f"approaching {lead}"
        parts.append(lead)
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]
    return text[0].upper() + text[1:] + "."


def build_vlm_prompt(
    objects: list[dict[str, Any]],
    text_lines: list[dict[str, Any]],
    question: Optional[str] = None,
) -> str:
    """Build a short, grounded prompt using verified YOLO detections and OCR text."""
    # Grounding small 256M VLMs with detector/OCR facts curbs hallucinated objects, sides, and labels.
    hints: list[str] = []
    if objects:
        top = rank_objects(objects)[:5]
        obj_bits = []
        for obj in top:
            pos = obj.get("position") or {}
            dist = f"{pos['distance_m']:.1f}m" if isinstance(pos.get("distance_m"), (int, float)) else pos.get("distance", "")
            side = pos.get("horizontal", "center")
            obj_bits.append(f"{obj['label']} ({side}, {dist})")
        hints.append("Verified objects: " + ", ".join(obj_bits) + ".")
    if text_lines:
        snippet = "; ".join(line["value"] for line in text_lines[:3])
        hints.append(f"Visible text: {snippet}.")

    context = " ".join(hints)
    if question and question.strip():
        # Cap question length to 180 chars so prompt tokens stay compact on CPU.
        q = question.strip()[:180]
        if context:
            return f"{context} Answer clearly in one short sentence for a blind user: {q}"
        return f"Answer clearly in one short sentence for a blind user: {q}"
    if context:
        return f"{context} Describe this scene in one short, natural sentence for a blind user."
    return "What is in this image? Answer in one short sentence."
