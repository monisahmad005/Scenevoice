"use client";

// Frame capture helpers.
// - Full scans capture up to 1024 px for accurate OCR and VLM detail.
// - Live mode captures a compact 512 px frame at 0.72 JPEG quality, cutting encode + transfer
//   + OpenCV decode latency drastically for smooth real-time hazard tracking.
// Note: active live capture constants below are tuned even tighter (416 px, JPEG 0.65).
// drawScaled() never upscales small sources (scale <= 1), fills #000 so transparent PNG/WebP alpha
// encodes cleanly to JPEG, and captureVideoFast() reuses a singleton liveCanvas to curb GC churn.

const MAX_SIDE = 1024;
const LIVE_SIDE = 416;
const THUMB_SIDE = 160;
let liveCanvas = null;

function drawScaled(source, width, height, maxSide, quality, reuseCanvas = null) {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const w = Math.max(1, Math.round(width * scale));
  const h = Math.max(1, Math.round(height * scale));
  const canvas = reuseCanvas || document.createElement("canvas");
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);
  return { url: canvas.toDataURL("image/jpeg", quality), w, h };
}

/** Grab the current video frame for a full scan (objects + depth + OCR + VLM). */
export function captureVideo(video) {
  if (!video || !video.videoWidth) return null;
  const full = drawScaled(video, video.videoWidth, video.videoHeight, MAX_SIDE, 0.85);
  const thumb = drawScaled(video, video.videoWidth, video.videoHeight, THUMB_SIDE, 0.68);
  return { image: full.url, frame: { w: full.w, h: full.h }, thumb: thumb.url };
}

/** Grab a compact video frame tuned for fast live tracking and Find mode. */
export function captureVideoFast(video) {
  if (!video || !video.videoWidth) return null;
  if (!liveCanvas && typeof document !== "undefined") liveCanvas = document.createElement("canvas");
  const fast = drawScaled(video, video.videoWidth, video.videoHeight, LIVE_SIDE, 0.65, liveCanvas);
  return { image: fast.url, frame: { w: fast.w, h: fast.h }, thumb: null };
}

/** Capture a loaded <img>. */
export function captureImage(img) {
  if (!img || !img.complete || !img.naturalWidth) return null;
  const full = drawScaled(img, img.naturalWidth, img.naturalHeight, MAX_SIDE, 0.86);
  const thumb = drawScaled(img, img.naturalWidth, img.naturalHeight, THUMB_SIDE, 0.68);
  return { image: full.url, frame: { w: full.w, h: full.h }, thumb: thumb.url };
}

/** Read a user-chosen file into a data URL suitable for display. */
export function readImageFile(file) {
  return new Promise((resolve, reject) => {
    if (!file || !file.type.startsWith("image/")) {
      reject(new Error("That file is not an image. Choose a JPG, PNG or WebP photo."));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve({ url: reader.result, name: file.name });
    reader.onerror = () => reject(new Error("The image could not be opened."));
    reader.readAsDataURL(file);
  });
}
