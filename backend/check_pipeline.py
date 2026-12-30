"""Run the real pipeline on image files and print the results and timings.

Usage (from the backend folder, with the venv active):
    python check_pipeline.py path\\to\\photo1.jpg path\\to\\photo2.jpg
"""

# Overview: Standalone CLI smoke-test and latency profiler for the real ML pipeline.
# Role: Bypasses FastAPI/HTTP to load all four vision slots (YOLO detector, depth estimator,
# OCR reader, and VLM) via `models` and execute `pipeline.analyze_image()` on local photos.
# Libraries: Python stdlib only (base64, json, mimetypes, sys, time, pathlib) plus local modules.

import base64
import json
import mimetypes
import sys
import time
from pathlib import Path

import models
import pipeline


def to_data_url(path: Path) -> str:
    """Encode a local image file as a base64 data URL matching browser uploads."""
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    """Load vision models sequentially and print structured diagnostics for each input image."""
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    # Monotonic high-resolution timer avoids wall-clock jumps during load/latency profiling.
    started = time.perf_counter()
    # Mirror models.preload_in_background(): load vision slots sequentially to bound peak RAM
    # (optional faster-whisper STT is intentionally skipped because CLI only tests images).
    for key in ("detector", "depth", "ocr", "vlm"):
        models.SLOTS[key].load()
    print(f"models loaded in {time.perf_counter() - started:.1f} s")
    print(json.dumps(models.status(), indent=2))
    for name in sys.argv[1:]:
        path = Path(name)
        result = pipeline.analyze_image(to_data_url(path))
        print(f"\n=== {path.name} ===")
        # Inspect description source (vlm vs template), CLAHE boost, dHash cache hit, active engines,
        # OCR fast-gate decision, ranked spatial detections, quality warnings, and per-stage ms.
        print("description:", result["description"], f"({result['description_source']}, model={result['description_model']})")
        print("enhanced:", result["enhanced"], "cache_hit:", result["cache_hit"])
        print("depth_engine:", result["depth_engine"], "ocr_engine:", result["ocr_engine"], "ocr_skipped:", result["ocr_skipped"])
        print("objects:", [(o["label"], o["confidence"], o["position"]["distance_m"], o["position"]["clock"]) for o in result["objects"]])
        print("text:", [t["value"] for t in result["text"]])
        print("warnings:", result["warnings"])
        print("timings ms:", result["processing_ms"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
