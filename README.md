# SceneVoice v3

Real-time multimodal scene understanding, 3D spatial audio, wake-word voice control, and gesture interaction for visually impaired users.
HCI & Computer Graphics, BSCS-14 C: Nadeem Mushtaq, Muhammad Bilal Tariq, Monis Ahmad.

Point a camera (or choose a photo) and SceneVoice **detects & tracks objects** (YOLO11n PT/ONNX), **estimates proximity & depth** (multi-cue OpenCV field or Depth Anything V2 ONNX), **reads printed text** (RapidOCR ONNX with EasyOCR fallback + fast blank-scene gate), and **describes the scene or answers follow-up questions** (grounded SmolVLM-256M with optional INT8 quantization). Everything runs locally on a CPU-only laptop.

## What's upgraded in v3

### 1. Speed & low latency
- **Progressive streaming (`POST /analyze/stream`):** streams `meta → objects + depth → text → description` over NDJSON so the user hears objects and hazards in **~150–250 ms** instead of waiting for OCR + VLM.
- **No CPU thread thrashing:** runs fast RapidOCR (ONNX, 5–10× faster than EasyOCR) *before* SmolVLM instead of oversubscribing PyTorch threads in parallel.
- **Fast blank-scene OCR gate:** cheap OpenCV Sobel-X gradient gate (~8 ms) skips OCR when no text candidates exist (bypassed when requesting text explicitly).
- **Live-mode optimization:** captures compact `512 px` frames (`YOLO_LIVE_IMGSZ=416`) instead of `1024 px` @ `640`.
- **Perceptual dHash frame cache:** repeated/static frames return in `<10 ms`.
- **Optional INT8 VLM quantization & ONNX YOLO export:** run `python backend/export_onnx.py` to generate `backend/weights/yolo11n.onnx`.

### 2. Higher accuracy
- **Per-class confidence thresholds:** higher sensitivity for critical hazards (`car`, `bus`, `truck`, `bicycle`, `person`) and stricter filtering for noisy indoor clutter.
- **Class-aware pinhole + ground-plane distance & clock-face direction:** reports `"on your left, 1.8 m"` and `"11 o'clock"` instead of raw box-area guesses.
- **Multi-object IoU tracker:** eliminates single-frame live flicker (2-frame confirmation), smooths distance/confidence, and flags **approaching hazards** immediately.
- **Low-light CLAHE auto-enhancement:** automatically boosts dark frames before YOLO & OCR.
- **Grounded VLM prompting & Visual Q&A:** injects verified YOLO objects and OCR text into SmolVLM prompts to curb hallucinations and answer follow-up questions (*"Is there a door?"*).
- **OCR line cleanup:** strips punctuation noise and deduplicates substring fragments.

### 3. Hands-free Wake Word & Voice Commands
- **Always-on wake word (`W` key or Settings):** `"Hey SceneVoice"` (with phonetic variants and customizable phrase), supporting both **one-breath commands** (*"Hey SceneVoice, read text"*) and a **6.5 s follow-up window** with chime + haptic confirmation.
- **Software echo suppression:** ignores self-spoken TTS while still allowing explicit `"stop"` / `"quiet"` barge-in.
- **Rich intents:** `describe`, `read text`, `find <object>`, `ask <question>`, `what's on my left / right`, `what's closest`, `hazards`, `audio sweep`, `live on / live off`, `gestures on / off`, `show depth / boxes`, `slower / faster`, `brief / detailed`, `repeat`, `pause`, `resume`, `stop`, `help`.
- **Optional offline STT backend:** `POST /transcribe` supports `faster-whisper` (`tiny.en` INT8) when installed.

### 4. Gesture Input & Computer Graphics Upgrades
- **MediaPipe webcam hand gestures (`G` key):** 21-point hand skeleton + hold-to-confirm radial ring rendered live on canvas with coarse eyes-free poses:
  - Open palm (hold) → Stop voice
  - Closed fist (hold) → Describe scene
  - Victory (2 fingers) → Read text
  - Thumbs up → Repeat
  - Index finger up → Voice command
  - Thumb down / ILY → Toggle live tracking
  - Palm swipe right / left → 3D audio sweep / Detail level
- **Eyes-free touch gestures:** double-tap preview = describe, long-press = voice, swipe right = read text, left = repeat, up = live, down = stop.
- **3D Binaural HRTF Spatial Audio (`E` key):** Web Audio `PannerNode` places detected objects in stereo 3D space; **Find Object Mode** guides you with a directional beacon ping.
- **CG HUD Canvas & 2.5D Egocentric Radar:** toggleable **All / Boxes / Depth / Off** overlay with bilinear depth heatmap, tracked distance tags, approach indicators, and polar radar minimap.

## Run it

**Backend:**

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# Optional faster YOLO ONNX export:
python export_onnx.py
uvicorn main:app --port 8000
```

*(Tip: set `USE_MOCK=true` in `backend/.env` to demo the full UI, streaming, depth heatmap, and radar instantly without downloading models.)*

**Frontend:**

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000 in Chrome or Edge (needed for Web Speech wake word & voice commands).

## Evaluation & Tests

- Backend tests: `cd backend && python -m unittest test_spatial.py -v`
- Frontend intent tests: `cd frontend && node --test app/_lib/intents.test.mjs`
- Evaluation report export: `GET http://localhost:8000/stats` or click **Export evaluation CSV** (`GET /stats/export`).

SceneVoice is an assistive information aid, not a mobility aid.
