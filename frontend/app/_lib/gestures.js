"use client";

import { useEffect, useRef, useState } from "react";
import { withQuietMediaPipeAsync, withQuietMediaPipeSync } from "./quietMediaPipe";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MODEL_URLS = [
  "/models/gesture_recognizer.task",
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
];

// Blind-friendly, coarse hand gestures requiring zero fine-motor precision.
export const GESTURE_MAP = {
  Open_Palm: { action: "stop", label: "Stop voice" },
  Closed_Fist: { action: "describe", label: "Describe scene" },
  Victory: { action: "read_text", label: "Read text" },
  Thumb_Up: { action: "repeat", label: "Repeat" },
  Pointing_Up: { action: "voice", label: "Voice command" },
  Thumb_Down: { action: "toggle_live", label: "Toggle live" },
  ILoveYou: { action: "toggle_live", label: "Toggle live" },
};

const HOLD_MS = 380;
const COOLDOWN_MS = 650;
const FRAME_INTERVAL_MS = 95; // ~10.5 FPS keeps CPU usage light alongside camera & video
const SWIPE_WINDOW_MS = 380;
const SWIPE_DELTA_X = 0.24;

let recognizerPromise = null;

async function loadRecognizer() {
  if (!recognizerPromise) {
    recognizerPromise = (async () => {
      const vision = await import("@mediapipe/tasks-vision");
      const fileset = await vision.FilesetResolver.forVisionTasks(WASM_URL);
      let lastError = null;
      for (const modelAssetPath of MODEL_URLS) {
        for (const delegate of ["GPU", "CPU"]) {
          try {
            return await withQuietMediaPipeAsync(() =>
              vision.GestureRecognizer.createFromOptions(fileset, {
                baseOptions: { modelAssetPath, delegate },
                runningMode: "VIDEO",
                numHands: 1,
                minHandDetectionConfidence: 0.55,
                minHandPresenceConfidence: 0.55,
                minTrackingConfidence: 0.5,
              })
            );
          } catch (err) {
            lastError = err;
          }
        }
      }
      throw lastError || new Error("Could not load hand gesture model.");
    })().catch((err) => {
      recognizerPromise = null;
      throw err;
    });
  }
  return recognizerPromise;
}

/**
 * Real-time webcam hand gesture engine powered by MediaPipe GestureRecognizer.
 * Returns { status, error, gestureState } where gestureState drives the 21-point
 * hand skeleton + hold-to-confirm radial ring rendered by CgHudCanvas.
 */
export function useHandGestures({ enabled, videoRef, activeCamera, resumeLiveArmed = false, onGesture, onError }) {
  const [status, setStatus] = useState("off"); // off | loading | ready | error
  const [error, setError] = useState(null);
  const [gestureState, setGestureState] = useState(null);
  const onGestureRef = useRef(onGesture);
  const onErrorRef = useRef(onError);
  const resumeLiveArmedRef = useRef(resumeLiveArmed);

  useEffect(() => {
    onGestureRef.current = onGesture;
    onErrorRef.current = onError;
    resumeLiveArmedRef.current = resumeLiveArmed;
  }, [onGesture, onError, resumeLiveArmed]);

  useEffect(() => {
    if (!enabled || !activeCamera) {
      const t = setTimeout(() => {
        setStatus("off");
        setError(null);
        setGestureState(null);
      }, 0);
      return () => clearTimeout(t);
    }

    let cancelled = false;
    let rafId = 0;
    let lastTick = 0;
    let lastTs = 0;
    let lastVideoTime = -1;
    let holdLabel = "";
    let holdStart = 0;
    let cooldownUntil = 0;
    let wristHistory = [];

    const start = async () => {
      setStatus("loading");
      setError(null);
      let recognizer;
      try {
        recognizer = await loadRecognizer();
      } catch {
        if (!cancelled) {
          const msg = "Hand gesture model could not load. Check internet access or place gesture_recognizer.task in frontend/public/models/.";
          setStatus("error");
          setError(msg);
          onErrorRef.current?.(msg);
        }
        return;
      }
      if (cancelled) return;
      setStatus("ready");

      const loop = () => {
        if (cancelled) return;
        rafId = requestAnimationFrame(loop);
        const now = performance.now();
        if (now - lastTick < FRAME_INTERVAL_MS) return;
        lastTick = now;

        const video = videoRef.current;
        if (!video || video.readyState < 2 || !video.videoWidth) return;
        if (video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;

        const ts = Math.max(lastTs + 1, Math.round(now));
        lastTs = ts;

        let result;
        try {
          result = withQuietMediaPipeSync(() => recognizer.recognizeForVideo(video, ts));
        } catch {
          return;
        }

        const landmarks = result?.landmarks?.[0] || null;
        if (!landmarks) {
          holdLabel = "";
          holdStart = 0;
          wristHistory = [];
          setGestureState(null);
          return;
        }

        // Dynamic palm swipe detection using wrist X velocity (landmark 0)
        const wrist = landmarks[0];
        wristHistory.push({ x: wrist.x, t: now });
        wristHistory = wristHistory.filter((pt) => now - pt.t <= SWIPE_WINDOW_MS);
        if (now >= cooldownUntil && wristHistory.length >= 3) {
          const first = wristHistory[0];
          const dx = wrist.x - first.x;
          if (Math.abs(dx) >= SWIPE_DELTA_X) {
            wristHistory = [];
            cooldownUntil = now + COOLDOWN_MS;
            holdLabel = "";
            holdStart = 0;
            // Camera view is usually mirrored for front vs back; map cleanly
            const action = dx > 0 ? "sweep" : "toggle_verbosity";
            const label = dx > 0 ? "Spatial sweep" : "Detail level";
            setGestureState({ landmarks, label, actionLabel: label, progress: 1 });
            onGestureRef.current?.(action, label);
            return;
          }
        }

        // Static pose hold-to-confirm detection
        const top = result?.gestures?.[0]?.[0];
        const category = top?.score >= 0.60 ? top.categoryName : "";
        const mapped = GESTURE_MAP[category];

        if (!mapped || now < cooldownUntil) {
          holdLabel = "";
          holdStart = 0;
          setGestureState({ landmarks, label: "", actionLabel: "", progress: 0 });
          return;
        }

        const isOpenResume = category === "Open_Palm" && resumeLiveArmedRef.current;
        const action = isOpenResume ? "resume_live" : mapped.action;
        const actionLabel = isOpenResume ? "Resume live" : mapped.label;

        if (category !== holdLabel) {
          holdLabel = category;
          holdStart = now;
        }
        const progress = Math.min(1, (now - holdStart) / HOLD_MS);
        setGestureState({ landmarks, label: category, actionLabel, progress });

        if (progress >= 1) {
          cooldownUntil = now + COOLDOWN_MS;
          holdLabel = "";
          holdStart = 0;
          onGestureRef.current?.(action, actionLabel);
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

  return { status, error, gestureState };
}
