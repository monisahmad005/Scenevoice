// Unit tests for activityLogic.js (classifyPoseActivity): verifies baseline standing,
// hand-raise/waving oscillation, fall angle, bending, sitting, lateral walk, and approaching scale.
// Run from frontend/: node --test app/_lib/activityLogic.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { classifyPoseActivity } from "./activityLogic.js";

function makePose(overrides = {}) {
  const lm = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0.9 }));
  // Upright standing baseline
  lm[11] = { x: 0.42, y: 0.30, visibility: 0.95 }; // L shoulder
  lm[12] = { x: 0.58, y: 0.30, visibility: 0.95 }; // R shoulder
  lm[13] = { x: 0.38, y: 0.44, visibility: 0.95 }; // L elbow
  lm[14] = { x: 0.62, y: 0.44, visibility: 0.95 }; // R elbow
  lm[15] = { x: 0.38, y: 0.56, visibility: 0.95 }; // L wrist
  lm[16] = { x: 0.62, y: 0.56, visibility: 0.95 }; // R wrist
  lm[23] = { x: 0.44, y: 0.58, visibility: 0.95 }; // L hip
  lm[24] = { x: 0.56, y: 0.58, visibility: 0.95 }; // R hip
  lm[25] = { x: 0.44, y: 0.78, visibility: 0.95 }; // L knee
  lm[26] = { x: 0.56, y: 0.78, visibility: 0.95 }; // R knee
  lm[27] = { x: 0.44, y: 0.94, visibility: 0.95 }; // L ankle
  lm[28] = { x: 0.56, y: 0.94, visibility: 0.95 }; // R ankle
  for (const [idx, pt] of Object.entries(overrides)) lm[Number(idx)] = { ...lm[Number(idx)], ...pt };
  return lm;
}

test("classifyPoseActivity detects standing baseline", () => {
  const res = classifyPoseActivity(makePose(), [], 1000);
  assert.equal(res.action, "standing");
  assert.equal(res.zone, "center");
});

test("classifyPoseActivity detects right hand raise and waving", () => {
  const raised = makePose({ 16: { x: 0.65, y: 0.12 } });
  assert.equal(classifyPoseActivity(raised, [], 1000).action, "raising_right_hand");

  const waveHistory = [
    { cx: 0.5, shoulderSpan: 0.16, torsoH: 0.28, rWristX: 0.60, lWristX: 0.38, t: 200 },
    { cx: 0.5, shoulderSpan: 0.16, torsoH: 0.28, rWristX: 0.70, lWristX: 0.38, t: 400 },
    { cx: 0.5, shoulderSpan: 0.16, torsoH: 0.28, rWristX: 0.58, lWristX: 0.38, t: 600 },
    { cx: 0.5, shoulderSpan: 0.16, torsoH: 0.28, rWristX: 0.69, lWristX: 0.38, t: 800 },
  ];
  assert.equal(classifyPoseActivity(raised, waveHistory, 1000).action, "waving");
});

test("classifyPoseActivity detects fallen, bending, sitting, walking, and approaching", () => {
  const fallen = makePose({
    11: { x: 0.25, y: 0.70 }, 12: { x: 0.25, y: 0.78 },
    23: { x: 0.58, y: 0.72 }, 24: { x: 0.58, y: 0.80 },
  });
  assert.equal(classifyPoseActivity(fallen, [], 1000).action, "fallen");

  const bending = makePose({
    11: { x: 0.60, y: 0.38 }, 12: { x: 0.72, y: 0.38 },
    23: { x: 0.44, y: 0.58 }, 24: { x: 0.54, y: 0.58 },
  });
  assert.equal(classifyPoseActivity(bending, [], 1000).action, "bending_down");

  const sitting = makePose({
    25: { x: 0.44, y: 0.63 }, 26: { x: 0.56, y: 0.63 },
    27: { x: 0.44, y: 0.88 }, 28: { x: 0.56, y: 0.88 },
  });
  assert.equal(classifyPoseActivity(sitting, [], 1000).action, "sitting");

  const walkHistory = [
    { cx: 0.22, shoulderSpan: 0.16, torsoH: 0.28, t: 100 },
    { cx: 0.32, shoulderSpan: 0.16, torsoH: 0.28, t: 450 },
    { cx: 0.42, shoulderSpan: 0.16, torsoH: 0.28, t: 800 },
  ];
  assert.equal(classifyPoseActivity(makePose(), walkHistory, 1000).action, "walking_right");

  const approachHistory = [
    { cx: 0.5, shoulderSpan: 0.11, torsoH: 0.20, t: 100 },
    { cx: 0.5, shoulderSpan: 0.125, torsoH: 0.23, t: 450 },
    { cx: 0.5, shoulderSpan: 0.14, torsoH: 0.25, t: 800 },
  ];
  assert.equal(classifyPoseActivity(makePose(), approachHistory, 1000).action, "approaching");
});
