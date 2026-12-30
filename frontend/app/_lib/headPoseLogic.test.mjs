// Unit tests for headPoseLogic.js (estimateHeadPose, classifyHeadMovement): verifies centered
// baseline, unmirrored static yaw/pitch/roll mapping, and dynamic nodding/shaking sequences.
// Run from frontend/: node --test app/_lib/headPoseLogic.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { classifyHeadMovement, estimateHeadPose } from "./headPoseLogic.js";

function makeFace({ noseX = 0.5, noseY = 0.52, rollDeg = 0 } = {}) {
  const pts = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5 }));
  const rad = (rollDeg * Math.PI) / 180;
  const eyeHalf = 0.08;
  pts[1] = { x: noseX, y: noseY }; // nose tip
  pts[10] = { x: 0.5, y: 0.28 }; // forehead
  pts[152] = { x: 0.5, y: 0.72 }; // chin
  pts[234] = { x: 0.34, y: 0.5 }; // left cheek
  pts[454] = { x: 0.66, y: 0.5 }; // right cheek
  pts[33] = { x: 0.5 - Math.cos(rad) * eyeHalf, y: 0.43 - Math.sin(rad) * eyeHalf };
  pts[263] = { x: 0.5 + Math.cos(rad) * eyeHalf, y: 0.43 + Math.sin(rad) * eyeHalf };
  return pts;
}

test("estimateHeadPose reports centered face near zero", () => {
  const pose = estimateHeadPose(makeFace());
  assert.ok(Math.abs(pose.yaw) < 0.05);
  assert.ok(Math.abs(pose.pitch) < 0.05);
  assert.ok(Math.abs(pose.rollDeg) < 1);
});

test("classifyHeadMovement detects static head turns, looking up/down, and tilt", () => {
  // Unmirrored camera: image-left (noseX < 0.5, rollDeg < 0) is the facing person's right.
  assert.equal(classifyHeadMovement(makeFace({ noseX: 0.42 }), [], 1000).action, "turned_right");
  assert.equal(classifyHeadMovement(makeFace({ noseX: 0.58 }), [], 1000).action, "turned_left");
  assert.equal(classifyHeadMovement(makeFace({ noseY: 0.44 }), [], 1000).action, "looking_up");
  assert.equal(classifyHeadMovement(makeFace({ noseY: 0.6 }), [], 1000).action, "looking_down");
  assert.equal(classifyHeadMovement(makeFace({ rollDeg: -24 }), [], 1000).action, "tilted_right");
  assert.equal(classifyHeadMovement(makeFace({ rollDeg: 24 }), [], 1000).action, "tilted_left");
});

test("classifyHeadMovement detects nodding and shaking sequences", () => {
  let history = [];
  const nodSeq = [0.52, 0.58, 0.50, 0.59, 0.51];
  let last = null;
  nodSeq.forEach((ny, idx) => {
    last = classifyHeadMovement(makeFace({ noseY: ny }), history, idx * 180);
    history.push(last.sample);
  });
  assert.equal(last.action, "nodding");
  assert.equal(last.dynamic, true);
  assert.match(last.spoken, /nodding/i);

  history = [];
  const shakeSeq = [0.5, 0.43, 0.57, 0.42, 0.56];
  shakeSeq.forEach((nx, idx) => {
    last = classifyHeadMovement(makeFace({ noseX: nx }), history, idx * 180);
    history.push(last.sample);
  });
  assert.equal(last.action, "shaking");
  assert.equal(last.dynamic, true);
  assert.match(last.spoken, /shaking/i);
});
