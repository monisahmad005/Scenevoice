"use client";

import { useEffect, useRef, useState } from "react";
import { classifyExpression, describeExpression, expressionShortLabel } from "./expressionLogic";
import { withQuietMediaPipeAsync, withQuietMediaPipeSync } from "./quietMediaPipe";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MODEL_URLS = [
  "/models/face_landmarker.task",
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
];

const FRAME_MS = 180; // ~5.5 FPS keeps CPU usage light alongside pose & gestures
const VOTE_WINDOW = 5;
const ANNOUNCE_COOLDOWN_MS = 3800;

let facePromise = null;

async function loadFaceLandmarker() {
  if (!facePromise) {
    facePromise = (async () => {
      const vision = await import("@mediapipe/tasks-vision");
      const fileset = await vision.FilesetResolver.forVisionTasks(WASM_URL);
      let lastError = null;
      for (const modelAssetPath of MODEL_URLS) {
        for (const delegate of ["GPU", "CPU"]) {
          try {
            return await withQuietMediaPipeAsync(() =>
              vision.FaceLandmarker.createFromOptions(fileset, {
                baseOptions: { modelAssetPath, delegate },
                runningMode: "VIDEO",
                numFaces: 2,
                outputFaceBlendshapes: true,
                minFaceDetectionConfidence: 0.5,
                minFacePresenceConfidence: 0.5,
                minTrackingConfidence: 0.45,
              })
            );
          } catch (err) {
            lastError = err;
          }
        }
      }
      throw lastError || new Error("Could not load face expression model.");
    })().catch((err) => {
      facePromise = null;
      throw err;
    });
  }
  return facePromise;
}

/**
 * Real-time facial expression tracker powered by MediaPipe FaceLandmarker blendshapes.
 * Captures smiling and angry expressions with temporal majority voting & cooldown gating.
 */
export function useExpressionTracker({ enabled, videoRef, activeCamera, onExpression, onError }) {
  const [status, setStatus] = useState("off"); // off | loading | ready | error
  const [expressionState, setExpressionState] = useState(null); // { faces: [...], expression, label, zone, spoken, confidence }
  const onExpressionRef = useRef(onExpression);
  const onErrorRef = useRef(onError);

  useEffect(() => {
    onExpressionRef.current = onExpression;
    onErrorRef.current = onError;
  }, [onExpression, onError]);

  useEffect(() => {
    if (!enabled || !activeCamera) {
      const t = setTimeout(() => {
        setStatus("off");
        setExpressionState(null);
      }, 0);
      return () => clearTimeout(t);
    }

    let cancelled = false;
    let rafId = 0;
    let lastTick = 0;
    let lastTs = 0;
    let lastVideoTime = -1;
    let votes = [];
    let lastSpoken = "";
    let lastSpokenAt = 0;

    const start = async () => {
      setStatus("loading");
      let landmarker;
      try {
        landmarker = await loadFaceLandmarker();
      } catch {
        if (!cancelled) {
          setStatus("error");
          onErrorRef.current?.("Facial expression model unavailable.");
        }
        return;
      }
      if (cancelled) return;
      setStatus("ready");

      const loop = () => {
        if (cancelled) return;
        rafId = requestAnimationFrame(loop);
        const now = performance.now();
        if (now - lastTick < FRAME_MS) return;
        lastTick = now;

        const video = videoRef.current;
        if (!video || video.readyState < 2 || !video.videoWidth) return;
        if (video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;

        const ts = Math.max(lastTs + 1, Math.round(now));
        lastTs = ts;

        let res;
        try {
          res = withQuietMediaPipeSync(() => landmarker.detectForVideo(video, ts));
        } catch {
          return;
        }

        const shapesList = res?.faceBlendshapes || [];
        const landmarksList = res?.faceLandmarks || [];
        if (!shapesList.length) {
          votes = [];
          setExpressionState(null);
          return;
        }

        const faces = shapesList.map((shape, idx) =>
          classifyExpression(shape?.categories || [], landmarksList[idx] || null)
        );
        // Prefer an active emotional expression (angry > smiling > neutral) as the primary highlight
        const primary =
          faces.find((f) => f.expression === "angry") ||
          faces.find((f) => f.expression === "smiling") ||
          faces[0];

        votes.push(primary.expression);
        if (votes.length > VOTE_WINDOW) votes.shift();
        const counts = new Map();
        for (const v of votes) counts.set(v, (counts.get(v) || 0) + 1);
        let stableExpr = primary.expression;
        let maxCount = 0;
        for (const [expr, count] of counts.entries()) {
          if (count > maxCount) {
            maxCount = count;
            stableExpr = expr;
          }
        }

        const label = expressionShortLabel(stableExpr);
        const spoken = describeExpression(stableExpr, primary.zone);

        setExpressionState({
          faces,
          expression: stableExpr,
          label,
          zone: primary.zone,
          confidence: primary.confidence,
          spoken,
        });

        if (
          (stableExpr === "smiling" || stableExpr === "angry") &&
          maxCount >= 3 &&
          (stableExpr !== lastSpoken || now - lastSpokenAt > 7000) &&
          now - lastSpokenAt >= ANNOUNCE_COOLDOWN_MS
        ) {
          lastSpoken = stableExpr;
          lastSpokenAt = now;
          onExpressionRef.current?.({
            expression: stableExpr,
            label,
            zone: primary.zone,
            confidence: primary.confidence,
            spoken,
            urgent: stableExpr === "angry",
            at: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
          });
        }
      };

      rafId = requestAnimationFrame(loop);
    };

    start();
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    };
  }, [enabled, activeCamera, videoRef]);

  return { status, expressionState };
}
