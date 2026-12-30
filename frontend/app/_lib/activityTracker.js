"use client";

import { useEffect, useRef, useState } from "react";
import { activityShortLabel, classifyPoseActivity, describeActivity } from "./activityLogic";
import { loadVisionTask, withQuietMediaPipeSync } from "./quietMediaPipe";

/*
 * Role: Client hook running MediaPipe PoseLandmarker (pose_landmarker_lite, float16, VIDEO mode)
 *   for up to 2 skeletons, feeding the primary person into classifyPoseActivity().
 * Cadence & gating: ~7 FPS (145 ms) leaves CPU headroom for STT; sliding sample history retains 1.4 s
 *   (wider than the 950 ms waving window); 5-frame majority vote suppresses single-frame flicker.
 * Speech triggers: safety alerts (fallen, approaching) need 2/5 votes & 2.2 s cooldown; routine
 *   actions need 3/5 votes & 3.2 s cooldown, repeating the same action only after 6 s.
 */
const MODEL_URLS = [
  "/models/pose_landmarker_lite.task",
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
];

const FRAME_MS = 145; // ~7 FPS balances responsive pose tracking with voice recognition headroom
const VOTE_WINDOW = 5;
const ANNOUNCE_COOLDOWN_MS = 3200;

let posePromise = null;

async function loadPoseLandmarker() {
  if (!posePromise) {
    posePromise = loadVisionTask({
      modelUrls: MODEL_URLS,
      create: (vision, fileset, { modelAssetPath, delegate }) =>
        vision.PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate },
          runningMode: "VIDEO",
          numPoses: 2,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.45,
        }),
    }).catch((err) => {
      posePromise = null;
      throw err;
    });
  }
  return posePromise;
}

/**
 * Real-time 33-point human pose & activity recognition hook (MediaPipe PoseLandmarker).
 * Detects waving, raising hands, reaching, walking left/right, approaching, sitting,
 * bending down, and possible falls with temporal voting and cooldown gating.
 */
export function useActivityTracker({ enabled, videoRef, activeCamera, onActivity, onError }) {
  const [status, setStatus] = useState("off"); // off | loading | ready | error
  const [poseState, setPoseState] = useState(null); // { poses: [...], action, label, zone, spoken }
  const onActivityRef = useRef(onActivity);
  const onErrorRef = useRef(onError);

  useEffect(() => {
    onActivityRef.current = onActivity;
    onErrorRef.current = onError;
  }, [onActivity, onError]);

  useEffect(() => {
    if (!enabled || !activeCamera) {
      const t = setTimeout(() => {
        setStatus("off");
        setPoseState(null);
      }, 0);
      return () => clearTimeout(t);
    }

    let cancelled = false;
    let rafId = 0;
    let lastTick = 0;
    let lastTs = 0;
    let lastVideoTime = -1;
    let history = [];
    let votes = [];
    let lastSpokenAction = "";
    let lastSpokenAt = 0;
    let warnedDetect = false;
    let hadPose = false;

    const start = async () => {
      setStatus("loading");
      let landmarker;
      try {
        landmarker = await loadPoseLandmarker();
      } catch (err) {
        console.warn("PoseLandmarker failed to load:", err);
        if (!cancelled) {
          setStatus("error");
          onErrorRef.current?.("Pose model unavailable (using fast pixel motion tracking instead).");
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

        // MediaPipe VIDEO mode requires strictly increasing integer timestamps; clamp prevents clock jitter crashes.
        const ts = Math.max(lastTs + 1, Math.round(now));
        lastTs = ts;

        let res;
        try {
          res = withQuietMediaPipeSync(() => landmarker.detectForVideo(video, ts));
        } catch (err) {
          if (!warnedDetect) {
            warnedDetect = true;
            console.warn("PoseLandmarker detectForVideo failed:", err);
          }
          return;
        }

        const poses = res?.landmarks || [];
        if (!poses.length) {
          history = [];
          votes = [];
          if (hadPose) {
            hadPose = false;
            setPoseState(null);
          }
          return;
        }
        hadPose = true;

        // Track primary person (largest / most prominent skeleton)
        const primary = poses[0];
        const classified = classifyPoseActivity(primary, history, now);
        if (classified.sample) {
          history.push(classified.sample);
          history = history.filter((s) => now - s.t <= 1400);
        }

        // Majority vote over last 5 frames for jitter-free activity recognition
        votes.push(classified.action);
        if (votes.length > VOTE_WINDOW) votes.shift();
        const counts = new Map();
        for (const v of votes) counts.set(v, (counts.get(v) || 0) + 1);
        let stableAction = classified.action;
        let maxCount = 0;
        for (const [act, c] of counts.entries()) {
          if (c > maxCount) {
            maxCount = c;
            stableAction = act;
          }
        }

        const label = activityShortLabel(stableAction);
        const spoken = describeActivity(stableAction, classified.zone);
        setPoseState({
          poses,
          action: stableAction,
          label,
          zone: classified.zone,
          spoken,
          confidence: classified.confidence,
        });

        // Announce meaningful activity changes (or safety alerts immediately!)
        const isSafety = stableAction === "fallen" || stableAction === "approaching";
        const minVote = isSafety ? 2 : 3;
        const cooldown = isSafety ? 2200 : ANNOUNCE_COOLDOWN_MS;
        if (
          stableAction !== "standing" &&
          stableAction !== "unknown" &&
          maxCount >= minVote &&
          (stableAction !== lastSpokenAction || now - lastSpokenAt > 6000) &&
          now - lastSpokenAt >= cooldown
        ) {
          lastSpokenAction = stableAction;
          lastSpokenAt = now;
          onActivityRef.current?.({
            action: stableAction,
            label,
            zone: classified.zone,
            spoken,
            urgent: isSafety,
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

  return { status, poseState };
}
