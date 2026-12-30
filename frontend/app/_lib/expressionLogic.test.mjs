// Unit tests for expressionLogic.js (classifyExpression): verifies neutral baseline, smiling with
// cheek squint and zone routing, angry brow/frown grimace suppression, wide-eye anger, and wide-eyed smile.
// Run from frontend/: node --test app/_lib/expressionLogic.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { classifyExpression } from "./expressionLogic.js";

function shapes(overrides = {}) {
  return Object.entries(overrides).map(([categoryName, score]) => ({ categoryName, score }));
}

test("classifyExpression detects neutral resting face", () => {
  const res = classifyExpression(shapes({ mouthSmileLeft: 0.08, mouthSmileRight: 0.06, browDownLeft: 0.05, browDownRight: 0.04 }));
  assert.equal(res.expression, "neutral");
  assert.equal(res.label, "");
});

test("classifyExpression detects smiling expression with cheek squint", () => {
  const face = [
    { x: 0.12, y: 0.2 },
    { x: 0.28, y: 0.5 },
  ];
  const res = classifyExpression(
    shapes({ mouthSmileLeft: 0.62, mouthSmileRight: 0.68, cheekSquintLeft: 0.4, cheekSquintRight: 0.35 }),
    face
  );
  assert.equal(res.expression, "smiling");
  assert.equal(res.label, "Smiling");
  assert.equal(res.zone, "left");
  assert.match(res.spoken, /left.*smiling/i);
});

test("classifyExpression detects angry expression from furrowed brows and frown", () => {
  const face = [
    { x: 0.42, y: 0.2 },
    { x: 0.58, y: 0.5 },
  ];
  const res = classifyExpression(
    shapes({ browDownLeft: 0.68, browDownRight: 0.72, mouthFrownLeft: 0.45, mouthFrownRight: 0.4, noseSneerLeft: 0.3 }),
    face
  );
  assert.equal(res.expression, "angry");
  assert.equal(res.label, "Angry");
  assert.equal(res.zone, "center");
  assert.match(res.spoken, /angry/i);
});

test("classifyExpression does not misclassify furrowed angry grimace as smiling", () => {
  const res = classifyExpression(
    shapes({ browDownLeft: 0.75, browDownRight: 0.78, mouthFrownLeft: 0.4, mouthFrownRight: 0.42, mouthSmileLeft: 0.22, mouthSmileRight: 0.2 })
  );
  assert.equal(res.expression, "angry");
});

test("classifyExpression detects angry expression when eyes are wide open", () => {
  const res = classifyExpression(shapes({ eyeWideLeft: 0.55, eyeWideRight: 0.52 }));
  assert.equal(res.expression, "angry");
  assert.equal(res.label, "Angry");
  assert.match(res.spoken, /angry/i);
});

test("classifyExpression keeps wide-eyed excited smile as smiling", () => {
  const res = classifyExpression(
    shapes({ mouthSmileLeft: 0.68, mouthSmileRight: 0.7, eyeWideLeft: 0.46, eyeWideRight: 0.44 })
  );
  assert.equal(res.expression, "smiling");
});

test("classifyExpression keeps slightly open resting eyes neutral", () => {
  const res = classifyExpression(shapes({ eyeWideLeft: 0.16, eyeWideRight: 0.14 }));
  assert.equal(res.expression, "neutral");
});

