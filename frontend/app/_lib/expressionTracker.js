"use client";

import { useEffect, useRef, useState } from "react";
import { classifyExpression, describeExpression, expressionShortLabel } from "./expressionLogic";
import { classifyHeadMovement, describeHeadMovement, headShortLabel } from "./headPoseLogic";
import { loadVisionTask, withQuietMediaPipeSync } from "./quietMediaPipe";

/*
 * Role: Client hook running MediaPipe FaceLandmarker (face_landmarker, float16, VIDEO mode, numFaces: 2,
 *   outputFaceBlendshapes: true) to drive both facial expression (blendshapes) and head pose/motion (478 landmarks).
 * Cadence & gating: ~5 FPS (200 ms); 5-frame majority vote for expressions (3/5 to speak, 3.8 s cooldown,
 *   7 s same-expression repeat); 4-frame vote for static head poses (2/4 to speak, 4.2 s cooldown, 8 s repeat).
 *   Dynamic head actions (nodding/shaking) skip headVotes because headPoseLogic already verifies multi-frame
 *   reversals, using a shorter 3.4 s cooldown.
 */
const MODEL_URLS = [
  "/models/face_landmarker.task",
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
];

const FRAME_MS = 200; // ~5 FPS captures expressions and head nods/shakes cleanly while leaving voice headroom
const VOTE_WINDOW = 5;
const HEAD_VOTE_WINDOW = 4;
const ANNOUNCE_COOLDOWN_MS = 3800;
const HEAD_STATIC_COOLDOWN_MS = 4200;
const HEAD_DYNAMIC_COOLDOWN_MS = 3400;

let facePromise = null;

async function loadFaceLandmarker() {
  if (!facePromise) {
    facePromise = loadVisionTask({
      modelUrls: MODEL_URLS,
      create: (vision, fileset, { modelAssetPath, delegate }) =>
        vision.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate },
          runningMode: "VIDEO",
          numFaces: 2,
          outputFaceBlendshapes: true,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.45,
        }),
    }).catch((err) => {
      facePromise = null;
      throw err;
    });
  }
  return facePromise;
}

/**
 * Real-time facial expression & head movement tracker powered by MediaPipe FaceLandmarker.
 * Captures smiling/angry expressions (blendshapes) plus head turns, tilts, looking up/down,
 * nodding, and head shaking (478 face landmarks) with temporal voting & cooldown gating.
 */
export function useExpressionTracker({ enabled, videoRef, activeCamera, onExpression, onHeadMove, onError }) {
  const [status, setStatus] = useState("off"); // off | loading | ready | error
  const [expressionState, setExpressionState] = useState(null);
  const onExpressionRef = useRef(onExpression);
  const onHeadMoveRef = useRef(onHeadMove);
  const onErrorRef = useRef(onError);

  useEffect(() => {
    onExpressionRef.current = onExpression;
    onHeadMoveRef.current = onHeadMove;
    onErrorRef.current = onError;
  }, [onExpression, onHeadMove, onError]);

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
    let headVotes = [];
    let headHistory = [];
    let lastSpoken = "";
    let lastSpokenAt = 0;
    let lastHeadSpoken = "";
    let lastHeadSpokenAt = 0;
    let warnedDetect = false;
    let hadFace = false;

    const start = async () => {
      setStatus("loading");
      let landmarker;
      try {
        landmarker = await loadFaceLandmarker();
      } catch (err) {
        console.warn("FaceLandmarker failed to load:", err);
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

        // MediaPipe VIDEO mode requires strictly increasing integer timestamps; clamp prevents duplicate-frame throws.
        const ts = Math.max(lastTs + 1, Math.round(now));
        lastTs = ts;

        let res;
        try {
          res = withQuietMediaPipeSync(() => landmarker.detectForVideo(video, ts));
        } catch (err) {
          if (!warnedDetect) {
            warnedDetect = true;
            console.warn("FaceLandmarker detectForVideo failed:", err);
          }
          return;
        }

        const shapesList = res?.faceBlendshapes || [];
        const landmarksList = res?.faceLandmarks || [];
        if (!shapesList.length && !landmarksList.length) {
          votes = [];
          headVotes = [];
          headHistory = [];
          if (hadFace) {
            hadFace = false;
            setExpressionState(null);
          }
          return;
        }
        hadFace = true;

        const faceCount = Math.max(shapesList.length, landmarksList.length);
        const faces = Array.from({ length: faceCount }, (_, idx) => {
          const expr = classifyExpression(shapesList[idx]?.categories || [], landmarksList[idx] || null);
          const head = classifyHeadMovement(
            landmarksList[idx] || null,
            idx === 0 ? headHistory : [],
            now,
            expr.zone
          );
          return { ...expr, head };
        });

        const primaryHead = faces[0]?.head;
        if (primaryHead?.sample) {
          headHistory.push(primaryHead.sample);
          headHistory = headHistory.filter((s) => now - s.t <= 1600).slice(-12);
        }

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

        const rawHeadAction = primaryHead?.action || "centered";
        let stableHead = rawHeadAction;
        let headMaxCount = 1;
        if (primaryHead?.dynamic) {
          // Nodding/shaking already require multi-frame oscillation in headPoseLogic, so skip static voting.
          headVotes = [];
        } else {
          headVotes.push(rawHeadAction);
          if (headVotes.length > HEAD_VOTE_WINDOW) headVotes.shift();
          const hCounts = new Map();
          for (const v of headVotes) hCounts.set(v, (hCounts.get(v) || 0) + 1);
          headMaxCount = 0;
          for (const [act, count] of hCounts.entries()) {
            if (count > headMaxCount) {
              headMaxCount = count;
              stableHead = act;
            }
          }
        }

        const label = expressionShortLabel(stableExpr);
        const spoken = describeExpression(stableExpr, primary.zone);
        const headLabel = headShortLabel(stableHead);
        const headSpoken = describeHeadMovement(stableHead, primary.zone);

        setExpressionState({
          faces,
          expression: stableExpr,
          label,
          zone: primary.zone,
          confidence: primary.confidence,
          spoken,
          headAction: stableHead,
          headLabel,
          headSpoken,
          headDynamic: Boolean(primaryHead?.dynamic),
        });

        const at = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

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
            at,
          });
        }

        const headCooldown = primaryHead?.dynamic ? HEAD_DYNAMIC_COOLDOWN_MS : HEAD_STATIC_COOLDOWN_MS;
        const headConfirmed = primaryHead?.dynamic || headMaxCount >= 2;
        if (
          stableHead !== "centered" &&
          headConfirmed &&
          (stableHead !== lastHeadSpoken || now - lastHeadSpokenAt > 8000) &&
          now - lastHeadSpokenAt >= headCooldown
        ) {
          lastHeadSpoken = stableHead;
          lastHeadSpokenAt = now;
          onHeadMoveRef.current?.({
            action: stableHead,
            label: headLabel,
            zone: primary.zone,
            spoken: headSpoken,
            dynamic: Boolean(primaryHead?.dynamic),
            at,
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
