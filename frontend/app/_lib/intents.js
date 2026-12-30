// Fuzzy phonetic wake-word matcher & natural-language voice intent engine.
// Pure JS (zero browser globals) so every rule is unit-tested with `node --test`.

/*
 * Wake matching pipeline:
 *   1. Exact longest-first word-boundary check across DEFAULT_WAKE_ALIASES + custom phrase variants.
 *   2. Sliding 1-2 token phoneticKey() + Levenshtein similarity across the first 10 tokens
 *      (threshold 0.66 after a greeting token with len >= 4, else 0.78 with len >= 5).
 * Echo suppression: rejects TTS overlap (>= 75% content-word overlap or substring) while ignoring
 *   short utterances (< 5 chars or < 3 content words) so brief barge-in commands like "stop" pass.
 * NLU precedence: mode toggles ("stop live") -> audio sweep -> shutdown/sleep -> volume/speed
 *   ("too quiet" must beat "quiet" -> stop) -> speech transport -> camera -> head/expression/activity
 *   -> find -> spatial -> verbosity -> OCR -> help -> describe -> explicit ask -> BoW -> open VLM ask.
 */
// ---- Text normalization & phonetic helpers ------------------------------------------

const DEFAULT_WAKE_ALIASES = [
  "hi scene voice",
  "hi scenevoice",
  "hi seen voice",
  "hi seems voice",
  "hi sin voice",
  "hi sing voice",
  "hi sing boys",
  "hi seen boys",
  "hi scene boys",
  "hi seen wise",
  "hi scene wise",
  "hi sin wise",
  "hi seen boss",
  "hi scene boss",
  "hi seen was",
  "hi scene was",
  "hi seen choice",
  "hi scene choice",
  "hi seen vice",
  "hi scene vice",
  "hi seam voice",
  "hi see voice",
  "hi c voice",
  "hi c boys",
  "hi sim voice",
  "hi say voice",
  "hi saint voice",
  "hi same voice",
  "hi in voice",
  "hi invois",
  "his in voice",
  "is in voice",
  "ice in voice",
  "i seen voice",
  "i scene voice",
  "i sing voice",
  "high scene voice",
  "high scenevoice",
  "high seen voice",
  "high seen wise",
  "high scene wise",
  "high sin voice",
  "high scene boys",
  "eye scene voice",
  "hey scenevoice",
  "hey scene voice",
  "hey seen voice",
  "hey seen wise",
  "hey scene wise",
  "hey seems voice",
  "hey sin voice",
  "hey sing voice",
  "hey sing boys",
  "hey seen boys",
  "hey scene boys",
  "hey seam voice",
  "hey see voice",
  "hey c voice",
  "hey sim voice",
  "hey say voice",
  "his scene voice",
  "hello scenevoice",
  "hello scene voice",
  "hay scene voice",
  "ok scenevoice",
  "okay scenevoice",
  "ok scene voice",
  "okay scene voice",
  "ok seen voice",
  "okay seen voice",
  "hey assistant",
  "scenevoice",
  "scene voice",
  "seen voice",
  "sin voice",
  "scene boys",
  "seen boys",
  "scene boss",
  "seen boss",
  "seen wise",
  "scene wise",
  "seems voice",
  "sing voice",
  "say voice",
];

const GREETINGS = new Set(["hi", "high", "eye", "i", "hey", "hay", "hello", "ok", "okay", "yo", "his", "is", "a", "he"]);

function normalize(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[“”"'.,!?;:()[\]{}]/g, " ")
    .replace(/\bwhat's\b|\bwhats\b/g, "what is")
    .replace(/\bwho's\b|\bwhos\b/g, "who is")
    .replace(/\bwhere's\b|\bwheres\b/g, "where is")
    .replace(/\bthat's\b|\bthats\b/g, "that is")
    .replace(/\bthere's\b|\btheres\b/g, "there is")
    .replace(/\bit's\b/g, "it is")
    .replace(/\bi'm\b/g, "i am")
    .replace(/\bcan't\b/g, "cannot")
    .replace(/\bdon't\b/g, "do not")
    .replace(/\s+/g, " ")
    .trim();
}

// Common Web Speech homophone & accent transcription fixes before intent parsing.
function repairStt(text) {
  return normalize(text)
    .replace(/\bdiscribe\b|\bdescrib\b|\bdcribe\b/g, "describe")
    .replace(/\brepeet\b|\brepeat it\b/g, "repeat")
    .replace(/\bpaws\b|\bpose speech\b/g, "pause")
    .replace(/\bretume\b|\bresum\b/g, "resume")
    .replace(/\bstop life\b|\blife off\b/g, "live off")
    .replace(/\blife on\b|\blife mode\b/g, "live on")
    .replace(/\bseen voice\b|\bsin voice\b|\bscene boys\b|\bseen boys\b|\bseems voice\b|\bsing voice\b|\bc voice\b|\bsay voice\b|\bseen wise\b|\bscene wise\b|\bseen boss\b|\bscene boss\b/g, "scenevoice")
    .replace(/\bscene voice\b/g, "scenevoice")
    .replace(/\bhazers?\b|\bhazart\b/g, "hazards")
    .replace(/\breed\b|\bred (?:the |this |that )?(?:text|sign|label|box|paper|medicine)\b/g, (m) => m.replace(/^(reed|red)/, "read"))
    .replace(/\bfine (?:my |the |a )?(cup|bottle|phone|door|chair|person|bag|book|exit|keys?|glasses|laptop)\b/g, "find $1")
    .replace(/\bsweet\b(?=\s|$)/g, "sweep")
    .replace(/\bshut\s+town\b|\bshot\s+down\b|\bshat\s+down\b/g, "shut down")
    .replace(/\bloud er\b/g, "louder");
}

// Lightweight Soundex-style folding: collapses sound-alike consonants/vowels (s/c/z, v/w, b/p, d/t, g/k/q)
// and duplicate letters so South Asian/British/US accent transcriptions align closely.
function phoneticKey(str) {
  return normalize(str)
    .replace(/\s+/g, "")
    .replace(/ph/g, "f")
    .replace(/c(?=[eiy])/g, "s")
    .replace(/[scz]/g, "s")
    .replace(/[vw]/g, "v")
    .replace(/[bp]/g, "b")
    .replace(/[dt]/g, "t")
    .replace(/[gkq]/g, "k")
    .replace(/oi|oy|ou|oo|o/g, "u")
    .replace(/ey|ee|ea|ie|ei|i|y/g, "i")
    .replace(/ng/g, "n")
    .replace(/(.)\1+/g, "$1");
}

// Space-optimized Levenshtein edit distance using a single rolling row (O(n) space, O(m*n) time).
function levenshtein(a, b) {
  const m = a.length;
  const n = b.length;
  if (!m) return n;
  if (!n) return m;
  const dp = Array.from({ length: n + 1 }, (_, i) => i);
  for (let i = 1; i <= m; i += 1) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j += 1) {
      const temp = dp[j];
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[j] = Math.min(dp[j] + 1, dp[j - 1] + 1, prev + cost);
      prev = temp;
    }
  }
  return dp[n];
}

function similarity(a, b) {
  if (!a || !b) return 0;
  const d = levenshtein(a, b);
  return 1 - d / Math.max(a.length, b.length);
}

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildWakeTargets(customPhrase) {
  const base = normalize(customPhrase);
  const set = new Set(DEFAULT_WAKE_ALIASES);
  if (base) {
    set.add(base);
    const bare = base.replace(/^(hey|hi|ok|okay|hello)\s+/, "").trim();
    if (bare.length >= 4) {
      set.add(bare);
      set.add(`hey ${bare}`);
      set.add(`ok ${bare}`);
      set.add(`okay ${bare}`);
      set.add(`hi ${bare}`);
    }
  }
  return [...set].sort((a, b) => b.length - a.length);
}

/**
 * Checks if a transcript contains the wake word using exact aliases AND
 * phonetic + Levenshtein fuzzy matching for South Asian/British/US accents and STT typos.
 */
export function matchWakeWord(transcript, customPhrase = "hi scene voice") {
  const norm = normalize(transcript);
  if (!norm) return { woke: false, command: "", phrase: "", score: 0 };

  const candidates = buildWakeTargets(customPhrase);
  for (const phrase of candidates) {
    const pattern = new RegExp(`(?:^|\\s)${escapeRegex(phrase)}(?:\\s+(.*))?$`, "i");
    const match = pattern.exec(norm);
    if (match) {
      return { woke: true, command: (match[1] || "").trim(), phrase, score: 1 };
    }
  }

  const coreRaw = normalize(customPhrase).replace(/^(hey|hi|ok|okay|hello)\s+/, "").trim() || "scenevoice";
  const corePhonetic = phoneticKey(coreRaw);
  const isDefault = coreRaw === "scenevoice" || coreRaw === "scene voice";
  const coreTargets = isDefault
    ? [corePhonetic, phoneticKey("scene voice"), phoneticKey("seen wise"), phoneticKey("assistant")]
    : [corePhonetic];
  const tokens = norm.split(" ");

  for (let i = 0; i < Math.min(tokens.length, 10); i += 1) {
    const startIdx = GREETINGS.has(tokens[i]) && i + 1 < tokens.length ? i + 1 : i;
    for (const span of [1, 2]) {
      if (startIdx + span > tokens.length) continue;
      const chunk = tokens.slice(startIdx, startIdx + span).join("");
      const hasGreeting = startIdx > i;
      if (chunk.length < (hasGreeting ? 4 : 5)) continue;
      const chunkPhon = phoneticKey(chunk);
      for (const target of coreTargets) {
        const score = similarity(chunkPhon, target);
        // Relax similarity to 0.66 after a greeting token ("hi/hey/ok ..."), keeping bare matches stricter (0.78).
        const threshold = hasGreeting ? 0.66 : 0.78;
        if (score >= threshold) {
          const rest = tokens.slice(startIdx + span).join(" ").trim();
          const matched = tokens.slice(i, startIdx + span).join(" ");
          return { woke: true, command: rest, phrase: matched, score: Number(score.toFixed(2)) };
        }
      }
    }
  }

  return { woke: false, command: "", phrase: "", score: 0 };
}

/** Returns true if a heard phrase closely overlaps what TTS is actively saying. */
export function isEchoOfSpeech(transcript, spokenText) {
  const heard = normalize(transcript);
  const spoken = normalize(spokenText);
  if (!heard || !spoken || heard.length < 5) return false;
  if (spoken.includes(heard)) return true;
  const heardWords = heard.split(" ").filter((w) => w.length > 2);
  if (heardWords.length < 3) return false;
  const spokenSet = new Set(spoken.split(" "));
  const overlap = heardWords.filter((w) => spokenSet.has(w)).length;
  return overlap / heardWords.length >= 0.75;
}

// ---- Intent parsing -----------------------------------------------------------------

const FIND_STOPWORDS = new Set(["a", "an", "the", "my", "me", "please", "some", "nearest", "closest", "is", "there", "can", "you", "help", "to", "for"]);

function cleanTarget(raw) {
  const words = normalize(raw)
    .split(" ")
    .filter((w) => w && !FIND_STOPWORDS.has(w));
  return words.slice(0, 2).join(" ");
}

const BAG_OF_WORDS = [
  { action: "describe", words: ["describe", "scene", "surroundings", "around", "looking", "ahead", "front", "view", "room", "explain", "see", "camera", "scan", "picture", "snapshot"] },
  { action: "activity", words: ["doing", "activity", "movement", "moving", "moved", "happening", "action", "walking", "waving", "sitting", "fallen", "fell", "gesture", "behavior"] },
  { action: "read_text", words: ["read", "text", "written", "label", "sign", "paper", "box", "bottle", "words", "letters", "spell", "says", "medicine"] },
  { action: "repeat", words: ["repeat", "again", "pardon", "replay", "what", "said"] },
  { action: "stop", words: ["stop", "quiet", "silence", "shut", "mute", "hush"] },
  { action: "sweep", words: ["sweep", "sonar", "ping", "stereo", "sound", "audio", "map"] },
  { action: "help", words: ["help", "commands", "guide", "instructions", "options", "manual"] },
];

/**
 * Multi-stage Natural Language Intent Parser for blind users.
 *   1. Repair STT homophones & contractions
 *   2. Match explicit / conversational rules (with safe precedence!)
 *   3. Bag-of-words synonym fallback scorer
 *   4. Route natural multi-word visual questions straight to VLM Visual Q&A (`ask`)
 */
export function parseIntent(transcript) {
  const raw = normalize(transcript);
  // Strip stray leading wake word if user repeated it inside the command window
  const stripped = raw.replace(/^(?:hey|hi|ok|okay|hello)?\s*(?:scenevoice|scene voice|seen voice|sin voice)\s*/, "").trim();
  const t = repairStt(stripped || raw);
  if (!t) return { action: "unknown", raw: "", confidence: 0 };

  // 1. Mode toggles with strict on/off precedence (fixes "stop live" matching "stop"!)
  if (/\b(resume\s+live(?:\s+mode)?|continue\s+live(?:\s+mode)?|resume\s+(?:the\s+)?camera|continue\s+(?:the\s+)?camera|resume\s+tracking|resume\s+(?:scenevoice|scene voice)|(?:scenevoice|scene voice)\s+resume)\b/.test(t)) {
    return { action: "resume_live", confidence: 0.98 };
  }
  if (/\b(stop live|live off|turn off live|disable live|end live|exit live|close live)\b/.test(t)) return { action: "live_off", confidence: 1 };
  if (/\b(live on|start live|turn on live|enable live|live mode|continuous mode)\b/.test(t)) return { action: "live_on", confidence: 1 };

  if (/\b(stop tracking|tracking off|activity off|disable tracking|turn off tracking|stop watching)\b/.test(t)) return { action: "tracking_off", confidence: 1 };
  if (/\b(start tracking|track activity|track movement|tracking on|activity on|enable tracking|turn on tracking|watch for motion|watch movement|track person|track people)\b/.test(t)) return { action: "tracking_on", confidence: 1 };

  if (/\b(stop finding|cancel find|clear find|stop search|stop looking for)\b/.test(t)) return { action: "find_cancel", confidence: 1 };
  if (/\b(gestures? off|stop gestures?|disable gestures?|turn off gestures?|hand off)\b/.test(t)) return { action: "gestures_off", confidence: 1 };
  if (/\b(gestures? on|start gestures?|enable gestures?|turn on gestures?|hand gestures?)\b/.test(t)) return { action: "gestures_on", confidence: 1 };
  if (/\b(radar off|hide radar|disable radar|turn off radar)\b/.test(t)) return { action: "radar_off", confidence: 1 };
  if (/\b(radar on|show radar|enable radar|turn on radar)\b/.test(t)) return { action: "radar_on", confidence: 1 };
  if (/\b(depth on|show depth|heatmap on|depth mode|depth map)\b/.test(t)) return { action: "hud_mode", value: "depth", confidence: 1 };
  if (/\b(depth off|boxes only|show boxes)\b/.test(t)) return { action: "hud_mode", value: "boxes", confidence: 1 };
  if (/\b(spatial audio off|sonar off|mute sonar|disable sonar|3d audio off)\b/.test(t)) return { action: "spatial_off", confidence: 1 };
  if (/\b(spatial audio on|sonar on|enable sonar|3d audio on)\b/.test(t)) return { action: "spatial_on", confidence: 1 };

  // Audio sweep
  if (/\b(sweep|sonar|scan audio|sound map|audio map|stereo scan|ping)\b/.test(t)) return { action: "sweep", confidence: 0.95 };

  // Shut down SceneVoice (stops camera & tracking and returns to mic wake screen)
  if (
    /\b(shut\s*down(?:\s+(?:scenevoice|scene voice|app))?|(?:scenevoice|scene voice)\s+shut\s*down|power\s+(?:off|down)(?:\s+(?:scenevoice|scene voice|app))?|turn\s+off\s+(?:scenevoice|scene voice|the\s+app|app)|close\s+(?:scenevoice|scene voice)|exit\s+(?:scenevoice|scene voice|the\s+app|app)|quit\s+(?:scenevoice|scene voice|the\s+app|app))\b/.test(t)
  ) {
    return { action: "shutdown", confidence: 0.98 };
  }

  // Return to mic-only wake screen ("go to sleep", "standby", "lock app")
  if (/\b(go to sleep|sleep mode|sleep|standby|lock app|lock scenevoice|hide screen|back to mic|return to mic|close app)\b/.test(t)) {
    return { action: "sleep", confidence: 0.96 };
  }

  // Volume & speed (kept above speech transport so "too quiet" isn't swallowed by "quiet" -> stop)
  if (/\b(max|full|maximum)\s+volume\b|\bvolume\s+(?:to\s+)?(?:max|full|maximum)\b/.test(t)) return { action: "volume_set", value: 1.0, confidence: 0.96 };
  if (/\b(min|minimum|lowest)\s+volume\b|\bvolume\s+(?:to\s+)?(?:min|minimum|lowest)\b/.test(t)) return { action: "volume_set", value: 0.1, confidence: 0.96 };
  const volSetMatch = /\b(?:set\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*(?:percent|%)?\b/.exec(t);
  if (volSetMatch) {
    const pct = Number(volSetMatch[1]);
    if (pct >= 0 && pct <= 100) return { action: "volume_set", value: Math.max(0.1, Math.min(1, pct / 100)), confidence: 0.96 };
  }
  if (/\b(volume\s+(?:up|app|higher)|turn\s+(?:the\s+)?volume\s+up|turn\s+up\s+(?:the\s+)?volume|raise\s+(?:the\s+)?volume|increase\s+(?:the\s+)?volume|make\s+(?:it\s+|the\s+volume\s+)?louder|louder|speak up|talk louder|too quiet)\b/.test(t)) {
    return { action: "volume", value: 0.2, confidence: 0.95 };
  }
  if (/\b(volume\s+(?:down|lower)|turn\s+(?:the\s+)?volume\s+down|turn\s+down\s+(?:the\s+)?volume|lower\s+(?:the\s+)?volume|decrease\s+(?:the\s+)?volume|make\s+(?:it\s+|the\s+volume\s+)?quieter|quieter|softer|too loud)\b/.test(t)) {
    return { action: "volume", value: -0.2, confidence: 0.95 };
  }
  if (/\b(slower|slow down|speak slower|talk slower|too fast)\b/.test(t)) return { action: "slower", confidence: 0.95 };
  if (/\b(faster|speed up|speak faster|talk faster|too slow)\b/.test(t)) return { action: "faster", confidence: 0.95 };

  // Speech transport
  if (/\b(resume|continue|unpause|keep going|go on)\b/.test(t)) return { action: "resume", confidence: 0.95 };
  if (/\b(pause|hold on|wait a second|wait a moment)\b/.test(t)) return { action: "pause", confidence: 0.95 };
  if (/\b(stop talking|stop speaking|be quiet|quiet please|stop|quiet|silence|mute|shut up|cancel)\b/.test(t)) return { action: "stop", confidence: 0.95 };
  if (/\b(repeat|say that again|say again|again please|again|pardon|come again|what did you say)\b/.test(t)) return { action: "repeat", confidence: 0.95 };

  // Camera & source
  if (/\b(switch camera|flip camera|front camera|back camera|rear camera|other camera|selfie camera|change camera)\b/.test(t)) return { action: "switch_camera", confidence: 0.95 };
  if (/\b(turn on camera|open camera|use camera|go back to live|back to live)\b/.test(t)) return { action: "source_camera", confidence: 0.9 };

  // Head movement / pose queries ("are they nodding?", "is he shaking his head?", "head movement")
  if (
    /\b(nod|nodding|nodded|shaking (?:their |his |her )?head|shake head|head shake|head movement|head pose|turned (?:their |his |her )?head|looking up|looking down|tilted (?:their |his |her )?head|check head)\b/.test(t)
  ) {
    return { action: "head", confidence: 0.95 };
  }

  // Facial expression queries ("are they smiling?", "is he angry?", "what is their mood?")
  if (
    /\b(smiling|smile|angry|mad|expression|mood|emotion|feeling|happy|upset|frowning|how (?:does|do) (?:he|she|they|the person) look|check expression|check mood)\b/.test(t)
  ) {
    return { action: "expression", confidence: 0.95 };
  }

  // Activity / movement queries (answered instantly from real-time pose + motion + SceneTracker!)
  if (
    /\b(what is (?:that |the )?(?:person|guy|man|woman|someone|he|she|they) doing|what are they doing|what is happening|what just happened|any movement|is anyone moving|did someone move|who moved|is someone (?:walking|waving|coming|approaching|sitting|standing|bending|falling)|did anyone (?:move|fall|walk)|check activity|check movement|check motion|activity status|tell me what moved)\b/.test(t)
  ) {
    return { action: "activity", confidence: 0.95 };
  }

  // Find object mode
  const findMatch = /\b(?:find|locate|look for|search for|help me find|spot)\s+(.+)/.exec(t);
  if (findMatch) {
    const target = cleanTarget(findMatch[1]);
    if (target) return { action: "find", value: target, confidence: 0.95 };
  }
  const whereIsMatch = /\bwhere is (?:the |my |a |an )?([a-z]+(?:\s+[a-z]+)?)\b/.exec(t);
  if (whereIsMatch) {
    const target = cleanTarget(whereIsMatch[1]);
    if (target && !["this", "that", "it", "everyone"].includes(target)) {
      return { action: "find", value: target, confidence: 0.9 };
    }
  }

  // Instant spatial queries
  if (/\b(on (?:my |the )?left|to the left|left side|anything left)\b/.test(t)) return { action: "spatial", value: "left", confidence: 0.95 };
  if (/\b(on (?:my |the )?right|to the right|right side|anything right)\b/.test(t)) return { action: "spatial", value: "right", confidence: 0.95 };
  if (/\b(closest|nearest|how close|distance|closest thing|nearest object)\b/.test(t)) return { action: "spatial", value: "closest", confidence: 0.95 };
  if (/\b(hazards?|danger|dangerous|is it safe|safe to walk|path clear|clear ahead|obstacles?|blocked|anything blocking)\b/.test(t)) return { action: "spatial", value: "hazards", confidence: 0.95 };
  if (/\b(how many people|any people|anyone around|anyone here|is someone there|is anyone there|who is here)\b/.test(t)) return { action: "spatial", value: "people", confidence: 0.92 };

  // Verbosity
  if (/\b(more detail|detailed|full detail|verbose|longer description|everything)\b/.test(t)) return { action: "verbosity", value: "detailed", confidence: 0.92 };
  if (/\b(brief|short|less detail|summary only|concise|keep it short)\b/.test(t)) return { action: "verbosity", value: "short", confidence: 0.92 };

  // OCR / Text
  if (/\b(read|what does (?:it|this|that|the sign|the label) say|what is written|any text|check text|read (?:this|that|the )?(?:text|label|sign|paper|box|bottle|note|screen|document))\b/.test(t)) {
    return { action: "read_text", confidence: 0.92 };
  }

  // Help
  if (/\b(help|commands|what can i say|how do i use|tutorial|instructions)\b/.test(t)) return { action: "help", confidence: 0.95 };

  // Core describe / scan
  if (
    /\b(describe|what do you see|what is in front|what is ahead|what is around|what am i looking at|tell me what you see|tell me about this|tell me what is here|explain this|explain the scene|look around|check ahead|what is here|scan|capture|take a picture|look)\b/.test(t)
  ) {
    return { action: "describe", confidence: 0.92 };
  }

  // Explicit Visual Q&A ("ask ...")
  const askMatch = /\bask\s+(.+)/.exec(t);
  if (askMatch && askMatch[1].trim().length >= 3) return { action: "ask", value: askMatch[1].trim(), confidence: 0.95 };
  if (/^(?:is there|are there|can you see|how many|what color|what colour|what kind|what type|what is (?:this|that|he|she)|does (?:this|that|it)|is (?:this|that|it|he|she)|do you see|tell me if)\b/.test(t)) {
    return { action: "ask", value: t, confidence: 0.9 };
  }

  // 3. Bag-of-words fuzzy intent fallback for garbled/partial STT
  const words = t.split(" ").filter((w) => w.length >= 3);
  if (words.length > 0 && words.length <= 5) {
    let best = null;
    for (const group of BAG_OF_WORDS) {
      let score = 0;
      for (const w of words) {
        if (group.words.includes(w)) score += 1.0;
        else if (group.words.some((kw) => kw.length >= 4 && similarity(w, kw) >= 0.78)) score += 0.75;
      }
      if (score >= 0.75 && (!best || score > best.score)) {
        best = { action: group.action, score };
      }
    }
    if (best) return { action: best.action, confidence: Math.min(0.85, 0.55 + best.score * 0.15) };
  }

  // 4. Smart Visual Q&A fallback: any natural multi-word utterance (3+ words) is sent to
  // grounded VLM Q&A instead of failing with "I did not understand".
  if (words.length >= 3) {
    return { action: "ask", value: t, confidence: 0.6 };
  }

  return { action: "unknown", raw: t, confidence: 0 };
}

/** Evaluate all Web Speech n-best alternatives and pick the highest-confidence intent. */
export function pickBestIntent(alternatives) {
  const list = (Array.isArray(alternatives) ? alternatives : [alternatives]).filter(Boolean);
  if (!list.length) return { action: "unknown", raw: "", confidence: 0, transcript: "" };
  let best = null;
  for (const text of list) {
    const intent = parseIntent(text);
    if (!best || (intent.confidence || 0) > (best.confidence || 0) || (best.action === "unknown" && intent.action !== "unknown")) {
      best = { ...intent, transcript: text };
    }
  }
  return best;
}
