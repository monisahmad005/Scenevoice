// Deterministic wake-word matcher & voice intent parser.
// Pure JS (no browser globals) so it can be unit-tested with `node --test`.

// Phonetic aliases Web Speech often produces for "SceneVoice".
const DEFAULT_WAKE_ALIASES = [
  "hey scenevoice",
  "hey scene voice",
  "hey seen voice",
  "hey sin voice",
  "hey seam voice",
  "hey see voice",
  "hi scenevoice",
  "hi scene voice",
  "ok scenevoice",
  "okay scenevoice",
  "ok scene voice",
  "okay scene voice",
  "scenevoice",
  "scene voice",
  "seen voice",
];

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function normalize(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[“”"'.,!?]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function buildWakeCandidates(customPhrase) {
  const base = normalize(customPhrase);
  const set = new Set(DEFAULT_WAKE_ALIASES);
  if (base) {
    set.add(base);
    if (base.startsWith("hey ")) {
      const bare = base.slice(4).trim();
      if (bare.length >= 4) {
        set.add(bare);
        set.add(`ok ${bare}`);
        set.add(`okay ${bare}`);
        set.add(`hi ${bare}`);
      }
    } else {
      set.add(`hey ${base}`);
      set.add(`ok ${base}`);
      set.add(`okay ${base}`);
    }
  }
  // Match longest aliases first so "hey scene voice" is stripped before "scene voice".
  return [...set].sort((a, b) => b.length - a.length);
}

/**
 * Checks if a transcript begins with or contains the wake word.
 * Supports one-breath commands: "Hey SceneVoice read the text" -> { woke: true, command: "read the text" }
 */
export function matchWakeWord(transcript, customPhrase = "hey scenevoice") {
  const norm = normalize(transcript);
  if (!norm) return { woke: false, command: "", phrase: "" };
  const candidates = buildWakeCandidates(customPhrase);
  for (const phrase of candidates) {
    const pattern = new RegExp(`(?:^|\\s)${escapeRegex(phrase)}(?:\\s+(.*))?$`, "i");
    const match = pattern.exec(norm);
    if (match) {
      return { woke: true, command: (match[1] || "").trim(), phrase };
    }
  }
  return { woke: false, command: "", phrase: "" };
}

/** Returns true if a heard phrase closely overlaps what TTS just spoke (echo guard). */
export function isEchoOfSpeech(transcript, spokenText) {
  const heard = normalize(transcript);
  const spoken = normalize(spokenText);
  if (!heard || !spoken || heard.length < 4) return false;
  if (spoken.includes(heard)) return true;
  const heardWords = heard.split(" ").filter((w) => w.length > 2);
  if (heardWords.length < 2) return false;
  const spokenSet = new Set(spoken.split(" "));
  const overlap = heardWords.filter((w) => spokenSet.has(w)).length;
  return overlap / heardWords.length >= 0.72;
}

const FIND_STOPWORDS = new Set(["a", "an", "the", "my", "me", "please", "some", "nearest", "closest"]);

function cleanTarget(raw) {
  const words = normalize(raw)
    .split(" ")
    .filter((w) => w && !FIND_STOPWORDS.has(w));
  return words.slice(0, 2).join(" ");
}

/**
 * Parse a spoken command into a structured action object:
 *   { action, value? }
 * Ordering matters: specific phrases ("stop live", "live off", "turn off gestures")
 * must be checked before generic tokens ("stop", "live").
 */
export function parseIntent(transcript) {
  const t = normalize(transcript);
  if (!t) return { action: "unknown", raw: "" };

  // Mode toggles with explicit on/off precedence (fixes "stop live" matching "stop"!)
  if (/\b(stop live|live off|turn off live|disable live|end live|exit live)\b/.test(t)) return { action: "live_off" };
  if (/\b(live on|start live|turn on live|enable live|live mode)\b/.test(t)) return { action: "live_on" };

  if (/\b(stop finding|cancel find|clear find|stop search)\b/.test(t)) return { action: "find_cancel" };
  if (/\b(gestures? off|stop gestures?|disable gestures?|turn off gestures?)\b/.test(t)) return { action: "gestures_off" };
  if (/\b(gestures? on|start gestures?|enable gestures?|turn on gestures?)\b/.test(t)) return { action: "gestures_on" };
  if (/\b(radar off|hide radar|disable radar)\b/.test(t)) return { action: "radar_off" };
  if (/\b(radar on|show radar|enable radar)\b/.test(t)) return { action: "radar_on" };
  if (/\b(depth on|show depth|heatmap on|depth mode)\b/.test(t)) return { action: "hud_mode", value: "depth" };
  if (/\b(depth off|boxes only|show boxes)\b/.test(t)) return { action: "hud_mode", value: "boxes" };
  if (/\b(spatial audio off|sonar off|mute sonar)\b/.test(t)) return { action: "spatial_off" };
  if (/\b(spatial audio on|sonar on|enable sonar)\b/.test(t)) return { action: "spatial_on" };

  // Audio sweep / sonar scan
  if (/\b(sweep|sonar|scan audio|sound map|audio map|ping)\b/.test(t)) return { action: "sweep" };

  // Speech transport
  if (/\b(resume|continue|unpause)\b/.test(t)) return { action: "resume" };
  if (/\b(pause|hold on|wait)\b/.test(t)) return { action: "pause" };
  if (/\b(stop|quiet|silence|mute|shut up|cancel)\b/.test(t)) return { action: "stop" };
  if (/\b(repeat|say again|again|pardon)\b/.test(t)) return { action: "repeat" };

  // Speaking speed
  if (/\b(slower|slow down|speak slower)\b/.test(t)) return { action: "slower" };
  if (/\b(faster|speed up|speak faster)\b/.test(t)) return { action: "faster" };

  // Camera switch
  if (/\b(switch camera|flip camera|front camera|back camera|other camera)\b/.test(t)) return { action: "switch_camera" };

  // Find object mode: "find my cup", "locate door", "look for a bottle"
  const findMatch = /\b(?:find|locate|look for|search for)\s+(.+)/.exec(t);
  if (findMatch) {
    const target = cleanTarget(findMatch[1]);
    if (target) return { action: "find", value: target };
  }

  // Spatial queries (answered locally from current detections in <5 ms!)
  if (/\b(on (?:my |the )?left|to the left|left side)\b/.test(t)) return { action: "spatial", value: "left" };
  if (/\b(on (?:my |the )?right|to the right|right side)\b/.test(t)) return { action: "spatial", value: "right" };
  if (/\b(closest|nearest|how close|distance)\b/.test(t)) return { action: "spatial", value: "closest" };
  if (/\b(hazard|hazards|danger|safe|clear ahead|obstacles?)\b/.test(t)) return { action: "spatial", value: "hazards" };

  // Explicit Visual Q&A ("ask is the door open", "what color is the cup", "how many people")
  const askMatch = /\bask\s+(.+)/.exec(t);
  if (askMatch && askMatch[1].trim().length >= 3) return { action: "ask", value: askMatch[1].trim() };
  if (/^(is there|are there|can you see|how many|what color|what colour|what kind of|what type of|where is|which way)\b/.test(t)) {
    return { action: "ask", value: t };
  }

  // Core actions
  if (/\b(read|what does it say|text|label|sign)\b/.test(t)) return { action: "read_text" };
  if (/\b(describe|what do you see|what is in front|whats in front|what is ahead|scan|look)\b/.test(t)) {
    return { action: "describe" };
  }
  if (/\b(detail|detailed|more detail|verbose)\b/.test(t)) return { action: "verbosity", value: "detailed" };
  if (/\b(brief|short|less detail|summary only)\b/.test(t)) return { action: "verbosity", value: "short" };
  if (/\b(help|commands|what can i say)\b/.test(t)) return { action: "help" };

  return { action: "unknown", raw: t };
}
