"use client";

// Non-speech feedback: short "earcons" (Web Audio tones) and vibration.
// Distinct patterns confirm capture, wake word, hand gestures, hazards, and errors immediately.
//
// Shares a lazy singleton AudioContext (also reused by spatialAudio.js) and resumes it when
// suspended by browser autoplay policy. Oscillator gain ramps from/to 0.0001 (never 0, which throws
// in exponentialRampToValueAtTime) with a 12 ms attack to avoid audible clicks/pops.

let context = null;

export function getAudioContext() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    context ??= new AudioCtx();
    if (context.state === "suspended") context.resume().catch(() => {});
    return context;
  } catch {
    return null;
  }
}

function tone(frequencies, { duration = 0.1, type = "sine", gap = 0.08, volume = 0.07 } = {}) {
  const ctx = getAudioContext();
  if (!ctx) return;
  try {
    const start = ctx.currentTime;
    frequencies.forEach((frequency, index) => {
      const oscillator = ctx.createOscillator();
      const gain = ctx.createGain();
      const at = start + index * gap;
      oscillator.type = type;
      oscillator.frequency.value = frequency;
      gain.gain.setValueAtTime(0.0001, at);
      gain.gain.exponentialRampToValueAtTime(volume, at + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, at + duration);
      oscillator.connect(gain).connect(ctx.destination);
      oscillator.start(at);
      oscillator.stop(at + duration + 0.03);
    });
  } catch {
    // audio is optional
  }
}

const PATTERNS = {
  capture: (scale) => tone([740], { duration: 0.07, type: "triangle", volume: 0.07 * scale }),
  success: (scale) => tone([523.25, 783.99], { duration: 0.14, volume: 0.07 * scale }),
  change: (scale) => tone([987.77], { duration: 0.08, type: "triangle", volume: 0.05 * scale }),
  error: (scale) => tone([329.63, 246.94], { duration: 0.2, gap: 0.14, volume: 0.07 * scale }),
  toggle: (scale) => tone([880], { duration: 0.05, type: "triangle", volume: 0.05 * scale }),
  wake: (scale) => tone([587.33, 880, 1174.66], { duration: 0.09, gap: 0.06, type: "sine", volume: 0.08 * scale }),
  gesture: (scale) => tone([659.25, 987.77], { duration: 0.08, gap: 0.055, type: "triangle", volume: 0.065 * scale }),
  hazard: (scale) => tone([440, 440, 587.33], { duration: 0.09, gap: 0.11, type: "sawtooth", volume: 0.045 * scale }),
};

const VIBRATIONS = {
  capture: 15,
  success: [20, 60, 20],
  error: [80, 50, 80],
  change: 25,
  toggle: 10,
  wake: [25, 35, 45],
  gesture: [18, 25, 18],
  hazard: [100, 40, 100, 40, 100],
};

export function cue(kind, settings) {
  if (typeof window === "undefined") return;
  const volScale = Math.max(0.1, Math.min(1, settings?.volume ?? 1));
  if (settings?.earcons !== false) PATTERNS[kind]?.(volScale);
  if (settings?.haptics !== false && navigator.vibrate) {
    try {
      navigator.vibrate(VIBRATIONS[kind] ?? 10);
    } catch {
      // ignore
    }
  }
}
