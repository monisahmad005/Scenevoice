"use client";

import { useEffect, useRef, useState } from "react";

// Zero-download, 100% offline real-time pixel motion tracker.
// Runs on a tiny 64x36 offscreen canvas (~0.3 ms/frame) so movement direction and
// active zone tracking always work even without backend calls or external models.
//
// Algorithm: converts RGBA frames via integer BT.601 luma ((77R + 150G + 29B) >> 8) and counts
// pixels with |delta| >= 28. Ratios < 0.018 are ignored as sensor noise; > 0.68 are flagged as
// global camera pan/shake. Direction uses centroid dx >= +/-0.14 across a 750 ms window (>= 3 samples).
// Event emission requires ratio >= 0.055 with 3.5 s same-zone / 2.0 s zone-change cooldown.

const W = 64;
const H = 36;
const DIFF_THRESH = 28;
const FRAME_MS = 180; // ~5.5 FPS keeps CPU light during motion alongside speech recognition

export function useMotionTracker({ enabled, videoRef, activeCamera, onMotionEvent }) {
  const [motion, setMotion] = useState(null);
  const onMotionRef = useRef(onMotionEvent);

  useEffect(() => {
    onMotionRef.current = onMotionEvent;
  }, [onMotionEvent]);

  useEffect(() => {
    if (!enabled || !activeCamera) {
      const t = setTimeout(() => setMotion(null), 0);
      return () => clearTimeout(t);
    }

    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    let prev = null;
    let rafId = 0;
    let lastTick = 0;
    let history = [];
    let lastEmit = 0;
    let lastZone = "";
    let wasActive = false;

    const loop = () => {
      rafId = requestAnimationFrame(loop);
      const now = performance.now();
      if (now - lastTick < FRAME_MS) return;
      lastTick = now;

      const video = videoRef.current;
      if (!video || video.readyState < 2 || !video.videoWidth) return;

      ctx.drawImage(video, 0, 0, W, H);
      const { data } = ctx.getImageData(0, 0, W, H);
      const luma = new Uint8Array(W * H);
      for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
        luma[p] = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
      }

      if (!prev) {
        prev = luma;
        return;
      }

      let count = 0;
      let sumX = 0;
      let sumY = 0;
      let minX = W;
      let maxX = 0;
      let minY = H;
      let maxY = 0;
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < W; x += 1) {
          const idx = y * W + x;
          const diff = Math.abs(luma[idx] - prev[idx]);
          if (diff >= DIFF_THRESH) {
            count += 1;
            sumX += x;
            sumY += y;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      prev = luma;

      const ratio = count / (W * H);
      if (ratio < 0.018) {
        if (wasActive) {
          wasActive = false;
          setMotion({ active: false, energy: ratio, zone: "center", direction: "" });
        }
        return;
      }
      wasActive = true;

      // Suppress full-frame camera shake/pan (over 68% of pixels changing at once)
      const isGlobalPan = ratio > 0.68;
      const cx = (sumX / count) / W;
      const cy = (sumY / count) / H;
      const zone = cx < 0.36 ? "left" : cx > 0.64 ? "right" : "center";

      history.push({ cx, t: now });
      history = history.filter((pt) => now - pt.t <= 750);
      let direction = "";
      if (history.length >= 3 && !isGlobalPan) {
        const dx = cx - history[0].cx;
        if (dx >= 0.14) direction = "right";
        else if (dx <= -0.14) direction = "left";
      }

      const box = !isGlobalPan
        ? { x: minX / W, y: minY / H, w: Math.max(0.08, (maxX - minX) / W), h: Math.max(0.08, (maxY - minY) / H) }
        : null;

      const payload = { active: !isGlobalPan, pan: isGlobalPan, energy: Math.min(1, ratio * 3.5), zone, cx, cy, direction, box };
      setMotion(payload);

      if (!isGlobalPan && ratio >= 0.055 && (now - lastEmit >= 3500 || (zone !== lastZone && now - lastEmit >= 2000))) {
        lastEmit = now;
        lastZone = zone;
        onMotionRef.current?.(payload);
      }
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [enabled, activeCamera, videoRef]);

  return motion;
}
