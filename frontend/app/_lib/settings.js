"use client";

import { useSyncExternalStore } from "react";

// User preferences persisted in localStorage.
// Exposed via useSyncExternalStore (SSR-safe with DEFAULT_SETTINGS snapshot).
// One-time sentinel flags (liveIntervalFastV1, gesturesDefaultOnV1) upgrade legacy saved
// defaults without overwriting deliberate changes the user makes after migration.
// applyToDocument() mirrors theme/textScale/reduceMotion onto <html> data-* attributes for CSS tokens.

const KEY = "scenevoice.settings";

export const DEFAULT_SETTINGS = {
  theme: "midnight", // midnight | daylight | contrast
  textScale: "md", // md | lg | xl
  reduceMotion: false,
  speak: true, // built-in voice; turn off when a screen reader is reading the live region
  rate: 1,
  volume: 1,
  voiceURI: "",
  speechLang: "en-GB", // en-GB | en-PK | en-IN | en-US | auto
  verbosity: "short", // short | detailed
  earcons: true,
  haptics: true,
  spatialAudio: true, // 3D HRTF directional audio sonar
  streaming: true, // progressive stage-by-stage results
  wakeWord: true, // always-on hands-free "Hi Scene Voice" listener
  wakePhrase: "hi scene voice",
  activityTracking: true, // real-time MediaPipe pose + offline pixel motion tracker
  gestures: true, // MediaPipe camera hand gestures (ON by default)
  touchGestures: true, // double-tap / swipe controls on viewfinder
  hudMode: "all", // all | boxes | depth | off
  showBoxes: true, // kept synced with hudMode for backwards compatibility
  showRadar: true, // 2.5D egocentric spatial radar minimap
  liveInterval: 0.35, // seconds target cadence between live-mode backend polls
  adaptive: true, // learn from behaviour (on this device only)
  onboarded: false,
};

let state = DEFAULT_SETTINGS;
let loaded = false;
const listeners = new Set();

function load() {
  if (loaded || typeof window === "undefined") return;
  loaded = true;
  try {
    const saved = JSON.parse(window.localStorage.getItem(KEY) || "{}");
    state = { ...DEFAULT_SETTINGS, ...saved };
    // Migrate legacy 1.0 s default once so existing browsers get faster live object recognition.
    if (!saved.liveIntervalFastV1 && Number(saved.liveInterval) === 1) {
      state.liveInterval = DEFAULT_SETTINGS.liveInterval;
    }
    // Migrate legacy gestures: false default once so existing browsers start with gestures ON.
    if (!saved.gesturesDefaultOnV1 && saved.gestures === false) {
      state.gestures = true;
    }
    if (!saved.theme) state.theme = document.documentElement.dataset.theme || DEFAULT_SETTINGS.theme;
  } catch {
    state = DEFAULT_SETTINGS;
  }
}

function applyToDocument(settings) {
  const root = document.documentElement;
  root.dataset.theme = settings.theme;
  root.dataset.scale = settings.textScale;
  if (settings.reduceMotion) root.dataset.motion = "reduce";
  else delete root.dataset.motion;
}

export function getSettings() {
  load();
  return state;
}

export function updateSettings(patch) {
  load();
  state = { ...state, ...patch };
  try {
    window.localStorage.setItem(KEY, JSON.stringify(state));
  } catch {
    // storage unavailable: still applies for this session
  }
  applyToDocument(state);
  listeners.forEach((listener) => listener());
}

function subscribe(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useSettings() {
  return useSyncExternalStore(subscribe, getSettings, () => DEFAULT_SETTINGS);
}
