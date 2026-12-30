"use client";

import { useSyncExternalStore } from "react";

// Wrapper around the Web Speech API (speechSynthesis).
// Fixes Chrome's stuck-speaking bug (where utterance.onend can be dropped after cancel),
// supports volume control, and exposes accurate echo metadata for the wake word engine.
//
// Key safeguards:
//   - `generation` counter invalidates stale onstart/onend/onerror callbacks after cancel().
//   - 250 ms watchdog resets state if synth goes idle (>300 ms grace) or stalls past 25 s;
//     getSpeechEchoInfo() also self-heals after 350 ms if snapshot drifted.
//   - splitSentences() packs sentences under 140 chars to prevent Chrome dropping long utterances.

let snapshot = { speaking: false, paused: false };
let lastText = "";
let endedAt = 0;
let startedAt = 0;
const listeners = new Set();
let generation = 0;
let watchdog = null;

function emit(patch) {
  snapshot = { ...snapshot, ...patch };
  listeners.forEach((listener) => listener());
}

function stopWatchdog() {
  if (watchdog) {
    clearInterval(watchdog);
    watchdog = null;
  }
}

function startWatchdog() {
  if (watchdog || typeof window === "undefined") return;
  watchdog = setInterval(() => {
    const synth = window.speechSynthesis;
    if (!synth) {
      stopWatchdog();
      return;
    }
    const elapsed = performance.now() - startedAt;
    // If Chrome actually finished speaking or stalled for >25s without firing onend, reset cleanly.
    if ((!synth.speaking && !synth.pending && elapsed > 300) || elapsed > 25000) {
      endedAt = performance.now();
      stopWatchdog();
      if (snapshot.speaking || snapshot.paused) emit({ speaking: false, paused: false });
    }
  }, 250);
}

function subscribe(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function speechSupported() {
  return typeof window !== "undefined" && "speechSynthesis" in window;
}

export function getSpeechEchoInfo() {
  const synth = typeof window !== "undefined" ? window.speechSynthesis : null;
  const actuallySpeaking = Boolean(synth && (synth.speaking || synth.pending));
  // Self-heal if snapshot drifted out of sync with browser speechSynthesis
  if (snapshot.speaking && !actuallySpeaking && performance.now() - startedAt > 350) {
    endedAt = performance.now();
    stopWatchdog();
    emit({ speaking: false, paused: false });
  }
  return { speaking: actuallySpeaking, lastText, endedAt };
}

export function clearSpeechEcho() {
  lastText = "";
  endedAt = 0;
}

export function isSpeechBusy() {
  const synth = typeof window !== "undefined" ? window.speechSynthesis : null;
  return Boolean(synth && (synth.speaking || synth.pending));
}

function splitSentences(text) {
  const parts = text.match(/[^.!?]+[.!?]+["”’)]*|[^.!?]+$/g) || [text];
  const chunks = [];
  for (const raw of parts) {
    const part = raw.trim();
    if (!part) continue;
    const last = chunks[chunks.length - 1];
    if (last && last.length + part.length < 140) chunks[chunks.length - 1] = `${last} ${part}`;
    else chunks.push(part);
  }
  return chunks;
}

export const speech = {
  speak(text, { rate = 1, volume = 1, voiceURI = "", interrupt = true, queue = false } = {}) {
    if (!speechSupported() || !text) return;
    const synth = window.speechSynthesis;
    if (!queue && !interrupt && (synth.speaking || synth.pending)) return;
    if (!queue) {
      // Incrementing `generation` invalidates onstart/onend/onerror callbacks from the cancelled speech.
      generation += 1;
      synth.cancel();
      lastText = text;
    } else {
      // Keep only the trailing 400 chars for echo comparison so unbounded queues don't dilute overlap checks.
      lastText = `${lastText} ${text}`.slice(-400);
    }
    const id = generation;
    startedAt = performance.now();
    startWatchdog();
    if (synth.paused) synth.resume();
    const voice = voiceURI ? synth.getVoices().find((v) => v.voiceURI === voiceURI) : null;
    const chunks = splitSentences(text);
    const clampedVol = Math.max(0.1, Math.min(1, volume));
    chunks.forEach((chunk, index) => {
      const utterance = new SpeechSynthesisUtterance(chunk);
      utterance.rate = rate;
      utterance.volume = clampedVol;
      if (voice) {
        utterance.voice = voice;
        utterance.lang = voice.lang;
      } else {
        utterance.lang = "en-US";
      }
      if (index === 0) {
        utterance.onstart = () => {
          if (id === generation) emit({ speaking: true, paused: false });
        };
      }
      if (index === chunks.length - 1) {
        const done = () => {
          if (id === generation) {
            endedAt = performance.now();
            stopWatchdog();
            emit({ speaking: false, paused: false });
          }
        };
        utterance.onend = done;
        utterance.onerror = done;
      }
      synth.speak(utterance);
    });
  },
  stop() {
    if (!speechSupported()) return;
    generation += 1;
    window.speechSynthesis.cancel();
    endedAt = performance.now();
    stopWatchdog();
    emit({ speaking: false, paused: false });
  },
  pause() {
    if (!speechSupported()) return;
    window.speechSynthesis.pause();
    emit({ paused: true });
  },
  resume() {
    if (!speechSupported()) return;
    window.speechSynthesis.resume();
    emit({ paused: false });
  },
};

const SERVER_STATE = { speaking: false, paused: false };

export function useSpeechState() {
  return useSyncExternalStore(
    subscribe,
    () => snapshot,
    () => SERVER_STATE
  );
}

// ---- Voices ---------------------------------------------------------------

let voices = [];
const voiceListeners = new Set();

function readVoices() {
  const next = window.speechSynthesis
    .getVoices()
    .filter((v) => v.lang?.toLowerCase().startsWith("en"))
    .map((v) => ({ voiceURI: v.voiceURI, name: v.name, lang: v.lang, local: v.localService }));
  if (next.length !== voices.length || next.some((v, i) => v.voiceURI !== voices[i]?.voiceURI)) {
    voices = next;
    voiceListeners.forEach((listener) => listener());
  }
}

function subscribeVoices(listener) {
  voiceListeners.add(listener);
  if (speechSupported()) {
    readVoices();
    window.speechSynthesis.addEventListener?.("voiceschanged", readVoices);
  }
  return () => {
    voiceListeners.delete(listener);
    if (speechSupported()) window.speechSynthesis.removeEventListener?.("voiceschanged", readVoices);
  };
}

const NO_VOICES = [];

export function useVoices() {
  return useSyncExternalStore(
    subscribeVoices,
    () => voices,
    () => NO_VOICES
  );
}
