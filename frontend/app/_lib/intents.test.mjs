import assert from "node:assert/strict";
import test from "node:test";
import { isEchoOfSpeech, matchWakeWord, parseIntent } from "./intents.js";

test("matchWakeWord detects default and phonetic variants with chained commands", () => {
  assert.deepEqual(matchWakeWord("Hey SceneVoice"), { woke: true, command: "", phrase: "hey scenevoice" });
  assert.deepEqual(matchWakeWord("hey seen voice read the text"), { woke: true, command: "read the text", phrase: "hey seen voice" });
  assert.deepEqual(matchWakeWord("okay scene voice, find my cup!"), { woke: true, command: "find my cup", phrase: "okay scene voice" });
  assert.equal(matchWakeWord("hello world").woke, false);
});

test("matchWakeWord supports custom wake phrase", () => {
  const res = matchWakeWord("hey guide describe ahead", "hey guide");
  assert.equal(res.woke, true);
  assert.equal(res.command, "describe ahead");
});

test("isEchoOfSpeech suppresses self-triggered TTS while ignoring unrelated commands", () => {
  assert.equal(isEchoOfSpeech("cup on your left close to you", "A cup on your left, close to you."), true);
  assert.equal(isEchoOfSpeech("stop", "A cup on your left, close to you."), false);
  assert.equal(isEchoOfSpeech("read the label", "A cup on your left, close to you."), false);
});

test("parseIntent fixes stop-live precedence and supports new advanced intents", () => {
  assert.deepEqual(parseIntent("stop live"), { action: "live_off" });
  assert.deepEqual(parseIntent("live on"), { action: "live_on" });
  assert.deepEqual(parseIntent("stop"), { action: "stop" });
  assert.deepEqual(parseIntent("find my water bottle"), { action: "find", value: "water bottle" });
  assert.deepEqual(parseIntent("what's on my left"), { action: "spatial", value: "left" });
  assert.deepEqual(parseIntent("what is closest"), { action: "spatial", value: "closest" });
  assert.deepEqual(parseIntent("any hazards"), { action: "spatial", value: "hazards" });
  assert.deepEqual(parseIntent("is there a door ahead"), { action: "ask", value: "is there a door ahead" });
  assert.deepEqual(parseIntent("ask what color is the car"), { action: "ask", value: "what color is the car" });
  assert.deepEqual(parseIntent("audio sweep"), { action: "sweep" });
  assert.deepEqual(parseIntent("enable gestures"), { action: "gestures_on" });
  assert.deepEqual(parseIntent("disable gestures"), { action: "gestures_off" });
  assert.deepEqual(parseIntent("show depth"), { action: "hud_mode", value: "depth" });
  assert.deepEqual(parseIntent("speak faster"), { action: "faster" });
  assert.deepEqual(parseIntent("read text"), { action: "read_text" });
});
