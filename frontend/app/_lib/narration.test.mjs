// Unit tests for narration.js (composeChange): verifies live-mode event precedence
// (new objects ahead of zone changes, and approaching warnings combined with new objects).
// Run from frontend/: node --test app/_lib/narration.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { composeChange } from "./narration.js";

const frame = { w: 416, h: 234 };

test("composeChange prioritizes new objects ahead of zone_change and activity", () => {
  const msg = composeChange(
    [
      { type: "zone_change", label: "person", from: "left", to: "center", track_id: 1, position: { horizontal: "center", distance_m: 2.0 } },
      { type: "new", label: "bottle", track_id: 2, position: { horizontal: "right", distance_m: 1.2 } },
    ],
    [],
    frame
  );
  assert.match(msg, /now in view/i);
  assert.match(msg, /bottle/i);
});

test("composeChange combines approaching warnings with new objects on the same frame", () => {
  const msg = composeChange(
    [
      { type: "approaching", label: "car", track_id: 1, position: { horizontal: "center", distance_m: 2.5 } },
      { type: "new", label: "cup", track_id: 3, position: { horizontal: "left", distance_m: 1.0 } },
    ],
    [],
    frame
  );
  assert.match(msg, /^Warning: car approaching/i);
  assert.match(msg, /Also in view: a cup/i);
});
