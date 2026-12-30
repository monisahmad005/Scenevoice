// Unit tests for intents.js (matchWakeWord, isEchoOfSpeech, parseIntent, pickBestIntent):
// verifies accent/fuzzy wake matching, TTS echo suppression, STT typo repairs, NLU precedence, and n-best selection.
// Run from frontend/: node --test app/_lib/intents.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { isEchoOfSpeech, matchWakeWord, parseIntent, pickBestIntent } from "./intents.js";

test("matchWakeWord detects hi scene voice, hey scenevoice, and accent-misheard variants", () => {
  assert.equal(matchWakeWord("Hi Scene Voice").woke, true);
  assert.equal(matchWakeWord("hi scenevoice").woke, true);
  assert.equal(matchWakeWord("high scene voice describe ahead").command, "describe ahead");
  assert.equal(matchWakeWord("hi seen voice read the text").command, "read the text");
  assert.equal(matchWakeWord("hi sing boys").woke, true);
  assert.equal(matchWakeWord("eye scene voice").woke, true);
  assert.equal(matchWakeWord("hi seen wise").woke, true);
  assert.equal(matchWakeWord("hi scene boss").woke, true);
  assert.equal(matchWakeWord("hi seen was").woke, true);
  assert.equal(matchWakeWord("ice in voice").woke, true);
  assert.equal(matchWakeWord("hi invois").woke, true);
  assert.equal(matchWakeWord("i seen voice").woke, true);
  assert.equal(matchWakeWord("Hey SceneVoice").woke, true);
  assert.equal(matchWakeWord("hey seems voice describe ahead").woke, true);
  assert.equal(matchWakeWord("his scene voice what is happening").command, "what is happening");
  assert.equal(matchWakeWord("hey c voice read this").woke, true);
  assert.equal(matchWakeWord("okay scene voice find my cup").command, "find my cup");
  assert.equal(matchWakeWord("hey assistant describe").woke, true);
  assert.equal(matchWakeWord("good morning everyone").woke, false);
  assert.equal(matchWakeWord("what time is it").woke, false);
  assert.equal(matchWakeWord("hello my friend").woke, false);
});

test("matchWakeWord supports custom wake phrases fuzzily", () => {
  const res = matchWakeWord("hey gyde describe ahead", "hey guide");
  assert.equal(res.woke, true);
  assert.equal(res.command, "describe ahead");
});

test("isEchoOfSpeech ignores short stop commands and detects TTS overlap", () => {
  assert.equal(isEchoOfSpeech("cup on your left close to you", "A cup on your left, close to you."), true);
  assert.equal(isEchoOfSpeech("stop", "A cup on your left, close to you."), false);
  assert.equal(isEchoOfSpeech("read the label", "A cup on your left, close to you."), false);
});

test("parseIntent understands natural blind-user speech, STT typos, sleep, and routes open questions to ask", () => {
  assert.equal(parseIntent("stop live").action, "live_off");
  assert.equal(parseIntent("stop life").action, "live_off");
  assert.equal(parseIntent("live on").action, "live_on");
  assert.equal(parseIntent("go to sleep").action, "sleep");
  assert.equal(parseIntent("standby").action, "sleep");
  assert.equal(parseIntent("scene voice shut down").action, "shutdown");
  assert.equal(parseIntent("shut down scene voice").action, "shutdown");
  assert.equal(parseIntent("shut down").action, "shutdown");
  assert.equal(parseIntent("shutdown").action, "shutdown");
  assert.equal(parseIntent("shot down").action, "shutdown");
  assert.equal(parseIntent("power off").action, "shutdown");
  assert.equal(matchWakeWord("scene voice shut down").command, "shut down");
  assert.equal(matchWakeWord("scenevoice resume").command, "resume");
  assert.equal(matchWakeWord("scene voice resume").command, "resume");
  assert.equal(parseIntent("scenevoice resume").action, "resume");
  assert.equal(parseIntent("resume live").action, "resume_live");
  assert.equal(parseIntent("continue live mode").action, "resume_live");
  assert.equal(parseIntent("discribe what am I looking at").action, "describe");
  assert.equal(parseIntent("tell me about this").action, "describe");
  assert.equal(parseIntent("what is that person doing").action, "activity");
  assert.equal(parseIntent("did someone move").action, "activity");
  assert.equal(parseIntent("what is happening").action, "activity");
  assert.equal(parseIntent("are they smiling").action, "expression");
  assert.equal(parseIntent("is he angry").action, "expression");
  assert.equal(parseIntent("are they nodding").action, "head");
  assert.equal(parseIntent("is he shaking his head").action, "head");
  assert.equal(parseIntent("what is written on this box").action, "read_text");
  assert.deepEqual(parseIntent("where is my phone"), { action: "find", value: "phone", confidence: 0.9 });
  assert.deepEqual(parseIntent("fine cup"), { action: "find", value: "cup", confidence: 0.95 });
  assert.equal(parseIntent("is the path clear").action, "spatial");
  assert.equal(parseIntent("how many people").value, "people");
  assert.equal(parseIntent("speak louder").action, "volume");
  assert.equal(parseIntent("quieter please").action, "volume");
  assert.deepEqual(parseIntent("volume up"), { action: "volume", value: 0.2, confidence: 0.95 });
  assert.deepEqual(parseIntent("volume down"), { action: "volume", value: -0.2, confidence: 0.95 });
  assert.equal(parseIntent("turn the volume up").value, 0.2);
  assert.equal(parseIntent("turn down the volume").value, -0.2);
  assert.deepEqual(parseIntent("too quiet"), { action: "volume", value: 0.2, confidence: 0.95 });
  assert.deepEqual(parseIntent("max volume"), { action: "volume_set", value: 1.0, confidence: 0.96 });
  assert.deepEqual(parseIntent("set volume to 50 percent"), { action: "volume_set", value: 0.5, confidence: 0.96 });
  assert.equal(parseIntent("track movement").action, "tracking_on");
  assert.equal(parseIntent("stop tracking").action, "tracking_off");
  assert.equal(parseIntent("is he holding a blue bag").action, "ask");
  assert.equal(parseIntent("what color is that chair").action, "ask");
});

test("pickBestIntent chooses the strongest n-best SpeechRecognition alternative", () => {
  const best = pickBestIntent(["hello nice day", "hi scene voice", "read text"]);
  assert.equal(best.action, "read_text");
});
