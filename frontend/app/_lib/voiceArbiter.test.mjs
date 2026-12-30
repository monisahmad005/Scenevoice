// Unit tests for voiceArbiter.js (shouldSpeakAmbient, isBargeInCommand): verifies voice-command
// quiet window, critical breakthroughs, capture suppression, cooldown gap, queuing, and barge-in guards.
// Run from frontend/: node --test app/_lib/voiceArbiter.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { AMBIENT_SPEECH_GAP_MS, isBargeInCommand, shouldSpeakAmbient } from "./voiceArbiter.js";

test("shouldSpeakAmbient silences background chatter while listening for a voice command", () => {
  assert.equal(
    shouldSpeakAmbient({
      voicePriority: true,
      busy: false,
      speaking: false,
      critical: false,
      allowQueue: true,
      now: 10000,
      lastAmbientAt: 0,
    }),
    false
  );
});

test("shouldSpeakAmbient lets critical fall or hazard warnings break through", () => {
  assert.equal(
    shouldSpeakAmbient({
      voicePriority: true,
      busy: false,
      speaking: true,
      critical: true,
      now: 1000,
      lastAmbientAt: 900,
    }),
    true
  );
});

test("shouldSpeakAmbient blocks overlapping non-urgent chatter and honors cooldown gap", () => {
  assert.equal(
    shouldSpeakAmbient({
      voicePriority: false,
      busy: false,
      speaking: true,
      critical: false,
      allowQueue: false,
      now: 10000,
      lastAmbientAt: 0,
    }),
    false
  );
  assert.equal(
    shouldSpeakAmbient({
      voicePriority: false,
      busy: false,
      speaking: false,
      critical: false,
      allowQueue: false,
      now: 5000,
      lastAmbientAt: 5000 - AMBIENT_SPEECH_GAP_MS + 100,
    }),
    false
  );
  assert.equal(
    shouldSpeakAmbient({
      voicePriority: false,
      busy: false,
      speaking: false,
      critical: false,
      allowQueue: false,
      now: 5000,
      lastAmbientAt: 5000 - AMBIENT_SPEECH_GAP_MS,
    }),
    true
  );
});

test("shouldSpeakAmbient allows urgent-free new object queuing when not in command mode", () => {
  assert.equal(
    shouldSpeakAmbient({
      voicePriority: false,
      busy: false,
      speaking: true,
      critical: false,
      allowQueue: true,
      now: 5000,
      lastAmbientAt: 4500,
    }),
    true
  );
});

test("shouldSpeakAmbient stays quiet during active scan capture", () => {
  assert.equal(
    shouldSpeakAmbient({
      voicePriority: false,
      busy: true,
      speaking: false,
      critical: true,
      now: 10000,
      lastAmbientAt: 0,
    }),
    false
  );
});

test("isBargeInCommand allows short urgent stop/shut down phrases and rejects stop sign or long sentences", () => {
  assert.equal(isBargeInCommand("stop"), true);
  assert.equal(isBargeInCommand("quiet please"), true);
  assert.equal(isBargeInCommand("scene voice shut down"), true);
  assert.equal(isBargeInCommand("shot down"), true);
  assert.equal(isBargeInCommand("stop sign"), false);
  assert.equal(isBargeInCommand("a person ahead walked past the stop sign"), false);
  assert.equal(isBargeInCommand("please stop talking right now buddy"), false);
});
