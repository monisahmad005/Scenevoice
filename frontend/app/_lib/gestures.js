"use client";

import { useEffect, useRef, useState } from "react";
import { loadVisionTask, withQuietMediaPipeSync } from "./quietMediaPipe";

/*
 * Role: Client hook running MediaPipe GestureRecognizer (gesture_recognizer, float16, VIDEO mode, numHands: 1)
 *   for coarse, blind-friendly gestures plus dynamic horizontal wrist swipes (landmark 0).
 * Timing & thresholds: ~8.7 FPS (115 ms); static gestures require confidence >= 0.60 and a 380 ms hold-to-confirm
 *   (rendered as a radial ring) to prevent accidental triggers; swipes need >= 0.24 normalized X displacement
 *   within 380 ms (>= 3 samples). Both share a 650 ms cooldown.
 * Contextual override: Open_Palm triggers "resume_live" instead of "stop" when resumeLiveArmedRef is true.
 */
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
const FRAME_INTERVAL_MS = 115; // ~8.7 FPS keeps gestures snappy with lower CPU contention during motion
const SWIPE_WINDOW_MS = 380;
const SWIPE_DELTA_X = 0.24;

let recognizerPromise = null;

async function loadRecognizer() {
  if (!recognizerPromise) {
    recognizerPromise = loadVisionTask({
      modelUrls: MODEL_URLS,
      create: (vision, fileset, { modelAssetPath, delegate }) =>
        vision.GestureRecognizer.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate },
          runningMode: "VIDEO",
          numHands: 1,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.55,
          minTrackingConfidence: 0.5,
        }),
    }).catch((err) => {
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
    let hadHand = false;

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

        // MediaPipe VIDEO mode requires strictly increasing integer timestamps per detect/recognize call.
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
          if (hadHand) {
            hadHand = false;
            setGestureState(null);
          }
          return;
        }
        hadHand = true;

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

        // Read via ref so arming/disarming resume_live never tears down the RAF loop or rebinds the recognizer.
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
