// Unit tests for quietMediaPipe.js (runMediaPipeInit): verifies strict serialization of
// concurrent MediaPipe initializations (maxActive === 1) and recovery after a rejected task.
// Run from frontend/: node --test app/_lib/quietMediaPipe.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { runMediaPipeInit } from "./quietMediaPipe.js";

test("runMediaPipeInit strictly serializes concurrent initializations and recovers from rejections", async () => {
  let active = 0;
  let maxActive = 0;
  const order = [];

  const task = (name, delayMs, shouldFail = false) =>
    runMediaPipeInit(async () => {
      active += 1;
      maxActive = Math.max(maxActive, active);
      order.push(`start:${name}`);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
      active -= 1;
      order.push(`end:${name}`);
      if (shouldFail) throw new Error(`${name} boom`);
      return name;
    });

  const results = await Promise.allSettled([
    task("pose", 20),
    task("face", 10, true),
    task("gesture", 5),
  ]);

  assert.equal(maxActive, 1);
  assert.deepEqual(order, [
    "start:pose",
    "end:pose",
    "start:face",
    "end:face",
    "start:gesture",
    "end:gesture",
  ]);
  assert.equal(results[0].status, "fulfilled");
  assert.equal(results[0].value, "pose");
  assert.equal(results[1].status, "rejected");
  assert.equal(results[2].status, "fulfilled");
  assert.equal(results[2].value, "gesture");
});
