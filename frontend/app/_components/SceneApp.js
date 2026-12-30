"use client";

/**
 * Main client orchestrator for SceneVoice once awakened past `WakeScreen`:
 * - Manages WebRTC camera lifecycle, auto-live startup, and frozen snapshot pinning.
 * - Runs progressive NDJSON streaming `describe()` scans (with latest-frame AbortController cancel).
 * - Coordinates real-time client trackers (MediaPipe pose, offline pixel motion, expression/head, hand gestures)
 *   alongside the backend live `SceneTracker` polling loop.
 * - Arbitrates ambient speech vs user voice commands (`voicePriorityRef` + `shouldSpeakAmbient`).
 * - Wires unified NLU intents, always-on wake word, push-to-talk, touch gestures, keyboard shortcuts,
 *   spatial audio beacons, adaptive feedback, and `sleep` vs `shutdown` transitions.
 */

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { effectiveRate, getProfile, observe } from "../_lib/adaptive";
import { useActivityTracker } from "../_lib/activityTracker";
import { analyze, analyzeStream, fetchHealth, resetTracker, sendFeedback } from "../_lib/api";
import { useExpressionTracker } from "../_lib/expressionTracker";
import { cue } from "../_lib/feedback";
import { useHandGestures } from "../_lib/gestures";
import { captureImage, captureVideo, captureVideoFast } from "../_lib/image";
import { pickBestIntent } from "../_lib/intents";
import { useMotionTracker } from "../_lib/motionTracker";
import {
  composeChange,
  composeNarration,
  composeObjectsGist,
  composeSpatialQuery,
  findMatchingObject,
  position,
  readTextNarration,
} from "../_lib/narration";
import { getSettings, updateSettings, useSettings } from "../_lib/settings";
import { guidePing, pingObject, spatialSweep } from "../_lib/spatialAudio";
import { speech, speechSupported, isSpeechBusy, useSpeechState } from "../_lib/speech";
import { useTouchGestures } from "../_lib/touchGestures";
import { shouldSpeakAmbient } from "../_lib/voiceArbiter";
import { useWakeWord } from "../_lib/wakeWord";
import ControlDock from "./ControlDock";
import { HelpDialog, SettingsDialog, WelcomeDialog } from "./Dialogs";
import InsightTabs from "./InsightTabs";
import NarrationCard from "./NarrationCard";
import PipelineCard from "./PipelineCard";
import RadarWidget from "./RadarWidget";
import TopBar from "./TopBar";
import Viewfinder from "./Viewfinder";

const HELP_SPOKEN =
  "SceneVoice help. Just say Hi Scene Voice followed by any natural request, like describe what's around me, what is that person doing, read this label, find my cup, is the path clear, speak louder, go to sleep, or ask any question. Keyboard: Space describes, R reads text, T toggles activity tracking, L toggles live tracking, W toggles wake word, G toggles hand gestures, E plays a 3D audio sweep, and S stops voice.";
const WELCOME_SPOKEN =
  "Welcome to SceneVoice. Activity tracking watches for movement and people waving, walking, sitting, or falling. Say Hi Scene Voice anytime to speak a command, or say sleep to return to the microphone screen.";
const MAX_HISTORY = 12;
const MAX_ACTIVITY_LOG = 18;

const noopSubscribe = () => () => {};

function voiceRate(settings) {
  return settings.adaptive ? effectiveRate(settings.rate) : settings.rate;
}

function voiceVolume(settings) {
  return settings.volume ?? 1;
}

function learnedPrefs(settings) {
  return settings.adaptive ? getProfile().prefs : {};
}

function timeNow() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function timeNowSec() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function makeId() {
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
}

// Shortcut guards: prevent Space from hijacking focused interactive controls, and prevent
// single-key shortcuts from firing while typing inside form inputs or dialogs.
function isInteractive(element) {
  if (!element || element === document.body) return false;
  const tag = element.tagName;
  if (["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A", "VIDEO"].includes(tag) || element.isContentEditable) return true;
  const role = element.getAttribute("role");
  return ["button", "radio", "tab", "switch", "checkbox", "slider", "link"].includes(role);
}

function isTextEntry(element) {
  if (!element) return false;
  const tag = element.tagName;
  return (tag === "INPUT" && !["range", "checkbox", "radio", "button"].includes(element.type)) || tag === "TEXTAREA" || tag === "SELECT" || element.isContentEditable;
}

// Adaptive backend health poller: polls every 2.5 s while vision models warm up,
// slows to 12 s once settled (ignoring optional `stt`), and retries every 4 s when offline.
function useHealth() {
  const [health, setHealth] = useState(null);
  useEffect(() => {
    let stopped = false;
    let timer;
    const poll = async () => {
      try {
        const data = await fetchHealth();
        if (stopped) return;
        setHealth({ ...data, online: true });
        const settled = Object.entries(data.models || {})
          .filter(([key]) => key !== "stt")
          .every(([, m]) => m.state !== "loading" && m.state !== "idle");
        timer = setTimeout(poll, settled ? 12000 : 2500);
      } catch {
        if (stopped) return;
        setHealth({ online: false });
        timer = setTimeout(poll, 4000);
      }
    };
    poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, []);
  return health;
}

export default function SceneApp({ initialCommand = null, onSleep = null }) {
  const settings = useSettings();
  const { speaking, paused } = useSpeechState();
  const health = useHealth();
  const voiceSupported = useSyncExternalStore(
    noopSubscribe,
    () => Boolean(window.SpeechRecognition || window.webkitSpeechRecognition),
    () => false
  );

  const videoRef = useRef(null);
  const imgRef = useRef(null);
  const streamRef = useRef(null);
  const busyRef = useRef(false);
  const scanAbortRef = useRef(null);
  const lastSpokenRef = useRef("");
  const handlersRef = useRef({});
  const recognitionRef = useRef(null);
  const facingRef = useRef("environment");
  const lastFindSpeakRef = useRef(0);
  const poseStateRef = useRef(null);
  const expressionStateRef = useRef(null);
  const pendingCommandRef = useRef(initialCommand);
  const greetedRef = useRef(false);
  const gestureCaptureRef = useRef(false);
  const autoLiveRef = useRef(true);
  const voicePriorityRef = useRef(false);
  const voiceQuietUntilRef = useRef(0);
  const lastAmbientSpeakRef = useRef(0);

  const [camera, setCamera] = useState({ state: "idle", error: null });
  const [pinned, setPinned] = useState(null);
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [activityLog, setActivityLog] = useState([]);
  const [liveOverlay, setLiveOverlay] = useState(null);
  const [live, setLive] = useState(false);
  const [liveLine, setLiveLine] = useState("");
  const [findTarget, setFindTarget] = useState("");
  const [status, setStatus] = useState({ tone: "idle", text: "Ready. Say “Hi Scene Voice” or press Space." });
  const [announcement, setAnnouncement] = useState({ text: "", n: 0 });
  const [highlight, setHighlight] = useState(null);
  const [listening, setListening] = useState(false);
  const [dialog, setDialog] = useState(null);
  const [feedback, setFeedback] = useState({});
  const [session, setSession] = useState({ scans: 0, totalMs: 0 });

  const activeCamera = camera.state === "ready" && !pinned;
  // Keep hand gesture tracking running even while a captured snapshot is pinned,
  // so opening the palm after closing the fist can resume live mode immediately.
  const gestureCameraActive = camera.state === "ready";

  // ---- Output: speech, screen reader and status line ---------------------------

  const say = useCallback((text, { tone = "idle", status: statusText, voice = true, interrupt = true, queue = false, remember = true } = {}) => {
    const s = getSettings();
    setStatus({ tone, text: statusText ?? text });
    setAnnouncement((a) => ({ text, n: a.n + 1 }));
    if (remember) lastSpokenRef.current = text;
    if (voice && s.speak) {
      speech.speak(text, { rate: voiceRate(s), volume: voiceVolume(s), voiceURI: s.voiceURI, interrupt, queue });
    }
  }, []);

  const pushActivity = useCallback((entry) => {
    const item = { id: makeId(), at: entry.at || timeNowSec(), ...entry };
    setActivityLog((prev) => [item, ...prev].slice(0, MAX_ACTIVITY_LOG));
    setLiveLine(entry.spoken || entry.label);
  }, []);

  // Ambient voice-priority gate: suppresses background pose/motion/tracker alerts while the
  // user is speaking a command (or within the 8 s quiet window), scanning, or TTS is busy.
  // Critical safety alerts (e.g. falls, approaching hazards) may still bypass via `critical: true`.
  const canSpeakAmbient = useCallback(({ critical = false, allowQueue = false } = {}) => {
    const now = performance.now();
    const voicePriority = voicePriorityRef.current || now < voiceQuietUntilRef.current;
    const allowed = shouldSpeakAmbient({
      voicePriority,
      busy: busyRef.current,
      speaking: isSpeechBusy(),
      critical,
      allowQueue,
      now,
      lastAmbientAt: lastAmbientSpeakRef.current,
    });
    if (allowed) lastAmbientSpeakRef.current = now;
    return allowed;
  }, []);

  // ---- Adaptive behaviour ---------------------------------------------------------

  const lastResultAtRef = useRef(null);
  const sinceResult = () => (lastResultAtRef.current == null ? null : performance.now() - lastResultAtRef.current);

  const learnFrom = (signal, ctx = {}) => {
    const s = getSettings();
    if (!s.adaptive) return;
    const message = observe(signal, { sinceResultMs: sinceResult(), rate: voiceRate(s), ...ctx });
    if (message) {
      setTimeout(() => {
        setAnnouncement((a) => ({ text: message, n: a.n + 1 }));
        setStatus({ tone: "ok", text: `Adapted: ${message} You can undo this in Settings.` });
        if (s.speak) speech.speak(message, { rate: voiceRate(getSettings()), volume: voiceVolume(getSettings()), voiceURI: s.voiceURI, queue: true });
      }, 50);
    }
  };

  // ---- Camera --------------------------------------------------------------------

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCamera({ state: "idle", error: null });
  }, []);

  // Camera lifecycle: validates secure context + getUserMedia, stops any prior stream tracks
  // before switching lenses, resets backend tracker state, and classifies permission/busy/missing errors.
  const startCamera = useCallback(async (facing = facingRef.current) => {
    if (!window.isSecureContext) {
      setCamera({ state: "error", error: "insecure" });
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamera({ state: "error", error: "missing" });
      return;
    }
    setCamera({ state: "starting", error: null });
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = stream;
      facingRef.current = facing;
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play().catch(() => {});
      }
      resetTracker();
      setCamera({ state: "ready", error: null });
    } catch (error) {
      const name = error?.name;
      const kind =
        name === "NotAllowedError" || name === "SecurityError"
          ? "blocked"
          : name === "NotReadableError" || name === "AbortError"
            ? "busy"
            : "missing";
      setCamera({ state: "error", error: kind });
      const s = getSettings();
      if (s.speak && kind === "blocked") {
        speech.speak("Camera access is blocked. Allow it in browser settings, then try again.", { rate: s.rate, volume: voiceVolume(s), voiceURI: s.voiceURI });
      }
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => startCamera(), 0);
    const streams = streamRef;
    return () => {
      clearTimeout(timer);
      streams.current?.getTracks().forEach((track) => track.stop());
    };
  }, [startCamera]);

  // One-shot auto-live startup: turns on continuous object tracking as soon as the camera
  // finishes initialising (unless paused on a frozen frame or manual scan). Cleared via `autoLiveRef`
  // so toggling Live off manually stays respected.
  useEffect(() => {
    if (!autoLiveRef.current) return;
    if (camera.state !== "ready" || pinned || busyRef.current) return;
    autoLiveRef.current = false;
    const t = setTimeout(() => {
      if (busyRef.current) return;
      resetTracker();
      setLive(true);
    }, 0);
    return () => clearTimeout(t);
  }, [camera.state, pinned]);

  const switchCamera = () => {
    const next = facingRef.current === "environment" ? "user" : "environment";
    startCamera(next);
    say(next === "user" ? "Front camera" : "Back camera", { voice: true });
  };

  // ---- Describe & Visual Q&A (progressive streaming + latest-frame cancel) --------

  const grab = () => {
    if (!pinned) return captureVideo(videoRef.current);
    return captureVideo(videoRef.current) ?? captureImage(imgRef.current);
  };

  // Captures a frame (preferring live video; falling back to the pinned <img> for follow-up Q&A),
  // aborts any in-flight scan so only the latest request wins, and streams NDJSON stages
  // (`objects` -> `text` -> `final`) when `s.streaming` is enabled so speech starts before OCR/VLM finish.
  const describe = async ({ question = null } = {}) => {
    const s = getSettings();
    const capture = grab();
    if (!capture) {
      cue("error", s);
      say(
        camera.state === "error"
          ? "The camera is not available. Connect a camera and try again."
          : "The camera is not ready yet. Try again in a moment.",
        { tone: "warn" }
      );
      return;
    }

    scanAbortRef.current?.abort();
    const controller = new AbortController();
    scanAbortRef.current = controller;

    busyRef.current = true;
    setBusy(true);
    setElapsed(0);
    setLive(false);
    setLiveOverlay(null);
    cue("capture", s);
    speech.stop();

    const capturedExpression =
      expressionStateRef.current?.expression === "smiling" || expressionStateRef.current?.expression === "angry"
        ? expressionStateRef.current
        : null;

    const id = makeId();
    let imageKey = pinned?.key;
    if (!question) {
      setPinned({ url: capture.image, key: id });
      imageKey = id;
    }
    setStatus({ tone: "loading", text: question ? `Answering: “${question}”…` : "Scanning objects & depth…" });
    setAnnouncement((a) => ({ text: question ? "Answering your question" : "Scanning scene", n: a.n + 1 }));

    let spokeGist = false;
    const partial = {
      id,
      imageKey,
      objects: [],
      text: [],
      depth_grid: [],
      description: "",
      expression: capturedExpression ? { expression: capturedExpression.expression, label: capturedExpression.label, zone: capturedExpression.zone, spoken: capturedExpression.spoken } : null,
      frame: capture.frame,
      timings: {},
      warnings: [],
      at: timeNow(),
      thumb: capture.thumb,
      image: capture.image,
      narration: "",
    };

    try {
      const finalize = (data) => {
        const next = {
          ...partial,
          scanId: data.scan_id,
          objects: Array.isArray(data.objects) ? data.objects : partial.objects,
          text: Array.isArray(data.text) ? data.text : partial.text,
          depth_grid: Array.isArray(data.depth_grid) ? data.depth_grid : partial.depth_grid,
          description: typeof data.description === "string" ? data.description : "",
          source: data.description_source,
          sourceLabel: data.description_model,
          cacheHit: Boolean(data.cache_hit),
          ocrSkipped: Boolean(data.ocr_skipped),
          enhanced: Boolean(data.enhanced),
          frame: data.frame ?? capture.frame,
          timings: data.processing_ms ?? {},
          warnings: Array.isArray(data.warnings) ? data.warnings : [],
        };
        const baseNarration = question && next.description ? next.description : composeNarration(next, s.verbosity, learnedPrefs(s));
        next.narration =
          !question && capturedExpression?.spoken && !baseNarration.toLowerCase().includes(capturedExpression.expression)
            ? `${capturedExpression.spoken} ${baseNarration}`
            : baseNarration;
        setResult(next);
        setHistory((items) => [next, ...items.filter((h) => h.id !== next.id)].slice(0, MAX_HISTORY));
        setSession((x) => ({ scans: x.scans + 1, totalMs: x.totalMs + (next.timings.total || 0) }));
        const counts = `${next.cacheHit ? "Cached · " : ""}${next.objects.length} ${next.objects.length === 1 ? "object" : "objects"}, ${next.text.length} text ${next.text.length === 1 ? "line" : "lines"} in ${((next.timings.total || 0) / 1000).toFixed(2)} s.`;
        cue(next.objects.length || next.text.length || next.description ? "success" : "error", s);
        say(next.narration, {
          tone: next.warnings.length ? "warn" : "ok",
          status: next.warnings.length ? `${counts} ${next.warnings[0]}` : counts,
          interrupt: !spokeGist,
          queue: spokeGist,
        });
        lastResultAtRef.current = performance.now();
        learnFrom("scan");
      };

      // Progressive NDJSON streaming: paint HUD + speak a short object gist as soon as stage 1 returns,
      // then queue the full grounded summary on `final` without interrupting the gist (`queue: spokeGist`).
      if (s.streaming) {
        await analyzeStream({
          image: capture.image,
          tasks: ["objects", "text", "describe"],
          question,
          signal: controller.signal,
          onEvent: (event) => {
            if (event.event === "objects") {
              partial.objects = Array.isArray(event.objects) ? event.objects : [];
              partial.depth_grid = Array.isArray(event.depth_grid) ? event.depth_grid : [];
              partial.timings = { ...partial.timings, ...(event.processing_ms || {}) };
              setResult({ ...partial });
              setStatus({ tone: "loading", text: `Found ${partial.objects.length} objects · reading text & summary…` });
              if (!question && partial.objects.length) {
                const top = partial.objects[0];
                if (s.spatialAudio) pingObject(top, partial.frame, { volume: 0.08 });
                const gist = composeObjectsGist(partial.objects, partial.frame);
                if (gist && s.speak) {
                  spokeGist = true;
                  speech.speak(gist, { rate: voiceRate(s), volume: voiceVolume(s), voiceURI: s.voiceURI, interrupt: true });
                }
              }
            } else if (event.event === "text") {
              partial.text = Array.isArray(event.text) ? event.text : [];
              partial.ocrSkipped = Boolean(event.ocr_skipped);
              partial.timings = { ...partial.timings, ...(event.processing_ms || {}) };
              setResult({ ...partial });
            } else if (event.event === "final") {
              finalize(event);
            }
          },
        });
      } else {
        const data = await analyze({ image: capture.image, tasks: ["objects", "text", "describe"], question, signal: controller.signal });
        finalize(data);
      }
    } catch (error) {
      if (error.cancelled) return;
      cue("error", s);
      say(error.message, { tone: "error" });
      setPinned(null);
    } finally {
      if (scanAbortRef.current === controller) {
        busyRef.current = false;
        setBusy(false);
      }
    }
  };

  useEffect(() => {
    if (!busy) return;
    const started = performance.now();
    const timer = setInterval(() => setElapsed(Math.floor((performance.now() - started) / 1000)), 500);
    return () => clearInterval(timer);
  }, [busy]);

  // ---- Real-Time Human Pose & Activity Tracking + Offline Motion Fallback --------

  const { status: activityStatus, poseState } = useActivityTracker({
    enabled: settings.activityTracking,
    videoRef,
    activeCamera,
    onActivity: (event) => {
      pushActivity({ ...event, source: "pose" });
      const s = getSettings();
      const critical = event.action === "fallen";
      if (s.activityTracking && s.speak && canSpeakAmbient({ critical })) {
        cue(event.urgent ? "hazard" : "change", s);
        say(event.spoken, {
          tone: event.urgent ? "warn" : "ok",
          interrupt: event.urgent,
          queue: false,
        });
      }
    },
    onError: (msg) => setStatus({ tone: "warn", text: msg }),
  });

  useEffect(() => {
    poseStateRef.current = poseState;
  }, [poseState]);

  const motionState = useMotionTracker({
    enabled: settings.activityTracking,
    videoRef,
    activeCamera,
    onMotionEvent: (evt) => {
      // Only speak generic pixel motion when pose landmarker doesn't currently have a skeleton
      if (poseStateRef.current?.poses?.length) return;
      const where = evt.zone === "center" ? "straight ahead" : `on your ${evt.zone}`;
      const spoken = evt.direction
        ? `Motion detected moving ${evt.direction} ${where}.`
        : `Movement detected ${where}.`;
      pushActivity({ action: "moving", label: evt.direction ? `Motion ${evt.direction}` : "Motion", zone: evt.zone, spoken, source: "motion" });
      const s = getSettings();
      if (s.activityTracking && s.speak && canSpeakAmbient()) {
        speech.speak(spoken, { rate: voiceRate(s), volume: voiceVolume(s), voiceURI: s.voiceURI, interrupt: false, queue: false });
      }
    },
  });

  // ---- Real-Time Facial Expression & Head Movement Tracking ----------------------

  const { expressionState } = useExpressionTracker({
    enabled: settings.activityTracking,
    videoRef,
    activeCamera,
    onExpression: (event) => {
      pushActivity({ ...event, action: event.expression, source: "expression" });
      const s = getSettings();
      if (s.activityTracking && s.speak && canSpeakAmbient()) {
        cue(event.urgent ? "hazard" : "change", s);
        say(event.spoken, {
          tone: event.urgent ? "warn" : "ok",
          interrupt: false,
          queue: false,
        });
      }
    },
    onHeadMove: (event) => {
      pushActivity({ ...event, source: "head" });
      const s = getSettings();
      if (s.activityTracking && s.speak && canSpeakAmbient()) {
        cue("change", s);
        say(event.spoken, {
          tone: "ok",
          interrupt: false,
          queue: false,
        });
      }
    },
    onError: (msg) => setStatus({ tone: "warn", text: msg }),
  });

  useEffect(() => {
    expressionStateRef.current = expressionState;
  }, [expressionState]);

  // ---- Other actions -------------------------------------------------------------

  const readText = () => {
    const s = getSettings();
    say(readTextNarration(result), { tone: result?.text.length ? "ok" : "idle" });
    if (result?.text.length) cue("toggle", s);
    learnFrom("readText", { resultTextLines: result?.text.length || 0 });
  };

  const replay = () => {
    if (!lastSpokenRef.current) {
      say("Nothing to repeat yet. Describe a scene first.");
      return;
    }
    say(lastSpokenRef.current, { status: "Repeating the last message." });
    learnFrom("repeat");
  };

  const stop = () => {
    if (speaking) learnFrom("earlyStop");
    speech.stop();
    setStatus({ tone: "idle", text: "Voice stopped." });
  };

  const togglePause = () => {
    if (!speechSupported()) return;
    if (paused) speech.resume();
    else if (speaking) speech.pause();
  };

  const adjustRate = (delta) => {
    const next = Math.round(Math.min(1.8, Math.max(0.6, getSettings().rate + delta)) * 10) / 10;
    updateSettings({ rate: next });
    say(`Speed ${next.toFixed(1)} times.`);
  };

  const adjustVolume = (delta) => {
    const prev = getSettings().volume ?? 1;
    const next = Math.round(Math.min(1.0, Math.max(0.1, prev + delta)) * 10) / 10;
    const pct = Math.round(next * 100);
    updateSettings({ volume: next });
    cue("toggle", getSettings());
    if (next === prev && delta > 0) {
      say(`Volume is already at maximum, ${pct} percent.`);
    } else if (next === prev && delta < 0) {
      say(`Volume is already at minimum, ${pct} percent.`);
    } else {
      say(`Volume ${delta > 0 ? "up" : "down"} to ${pct} percent.`);
    }
  };

  const setVolume = (level) => {
    const next = Math.round(Math.min(1.0, Math.max(0.1, level)) * 10) / 10;
    updateSettings({ volume: next });
    cue("toggle", getSettings());
    say(`Volume set to ${Math.round(next * 100)} percent.`);
  };

  const setVerbosity = (verbosity) => {
    updateSettings({ verbosity });
    cue("toggle", getSettings());
    if (result) {
      const narration = composeNarration(result, verbosity, learnedPrefs(getSettings()));
      const updated = { ...result, narration };
      setResult(updated);
      setHistory((items) => items.map((item) => (item.id === updated.id ? updated : item)));
      say(narration, { status: verbosity === "detailed" ? "Detailed results." : "Brief results." });
    } else {
      say(verbosity === "detailed" ? "Detailed results" : "Brief results");
    }
  };

  const toggleVerbosity = () => setVerbosity(getSettings().verbosity === "short" ? "detailed" : "short");

  const toggleLive = () => {
    const s = getSettings();
    if (live) {
      autoLiveRef.current = false;
      setLive(false);
      setLiveOverlay(null);
      cue("toggle", s);
      say("Live object tracking off.");
      return;
    }
    if (camera.state !== "ready") {
      say("Live tracking needs the camera to be ready first.", { tone: "warn" });
      return;
    }
    gestureCaptureRef.current = false;
    setPinned(null);
    resetTracker();
    setLive(true);
    cue("toggle", s);
    say("Live object tracking on. I will report movement, zone changes, and approaching hazards.");
  };

  const toggleActivity = () => {
    const next = !getSettings().activityTracking;
    updateSettings({ activityTracking: next });
    cue("toggle", getSettings());
    say(next ? "Activity and movement tracking on." : "Activity tracking off.");
  };

  const reportActivity = () => {
    const currentPose = poseStateRef.current;
    if (currentPose?.spoken && currentPose.action !== "standing") {
      say(currentPose.spoken, { tone: currentPose.action === "fallen" ? "warn" : "ok" });
      return;
    }
    if (expressionStateRef.current?.headSpoken) {
      say(expressionStateRef.current.headSpoken, { tone: "ok" });
      return;
    }
    if (currentPose?.spoken) {
      say(currentPose.spoken, { tone: "ok" });
      return;
    }
    if (activityLog.length) {
      say(`Latest activity: ${activityLog[0].spoken || activityLog[0].label}`);
      return;
    }
    if (motionState?.active) {
      say(`Movement detected ${motionState.zone === "center" ? "straight ahead" : `on your ${motionState.zone}`}.`);
      return;
    }
    say("No movement or person activity detected right now. Make sure the camera is on.");
  };

  const reportExpression = () => {
    const current = expressionStateRef.current;
    if (current?.spoken) {
      say(current.spoken, { tone: current.expression === "angry" ? "warn" : "ok" });
      return;
    }
    if (current) {
      say("The person looks neutral right now — neither smiling nor angry.");
      return;
    }
    if (result?.expression?.spoken) {
      say(`In the captured scan: ${result.expression.spoken}`, {
        tone: result.expression.expression === "angry" ? "warn" : "ok",
      });
      return;
    }
    const latestExpr = activityLog.find((entry) => entry.source === "expression");
    if (latestExpr?.spoken) {
      say(`Latest expression: ${latestExpr.spoken}`, {
        tone: latestExpr.action === "angry" ? "warn" : "ok",
      });
      return;
    }
    say("No face is clearly visible right now. Aim the camera toward a person's face.");
  };

  const reportHead = () => {
    const current = expressionStateRef.current;
    if (current?.headSpoken) {
      say(current.headSpoken, { tone: "ok" });
      return;
    }
    if (current) {
      say("The person's head is facing straight ahead right now.");
      return;
    }
    const latestHead = activityLog.find((entry) => entry.source === "head");
    if (latestHead?.spoken) {
      say(`Latest head movement: ${latestHead.spoken}`, { tone: "ok" });
      return;
    }
    say("No face is clearly visible right now. Aim the camera toward a person's face.");
  };

  const startFind = (target) => {
    const cleaned = (target || "").trim();
    if (!cleaned) return;
    setFindTarget(cleaned);
    if (camera.state === "ready") {
      setPinned(null);
      setLive(true);
      say(`Searching for ${cleaned}. Pan slowly and follow the stereo sonar beacon.`);
    } else if (result?.objects?.length) {
      const found = findMatchingObject(cleaned, result.objects, result.frame);
      if (found) {
        if (getSettings().spatialAudio) guidePing(found, result.frame);
        const w = position(found.box, result.frame, found.position);
        say(`Found ${found.label} at ${w.clock}, ${w.phrase}.`);
      } else {
        say(`No ${cleaned} found in the current image.`);
      }
    } else {
      say(`Describe a scene or turn on the camera to find ${cleaned}.`);
    }
  };

  const clearFind = () => {
    setFindTarget("");
    say("Stopped searching.", { voice: true });
  };

  const playSweep = () => {
    const active = live && liveOverlay ? liveOverlay : result;
    if (!active?.objects?.length) {
      say("Nothing mapped yet. Describe a scene first.", { tone: "warn" });
      return;
    }
    const count = spatialSweep(active.objects, active.frame);
    say(`Playing 3D spatial sweep for ${count} objects, left to right.`, { status: `3D audio sweep (${count} objects)`, voice: false });
  };

  const speakHelp = () => say(HELP_SPOKEN, { status: "Reading the help aloud." });

  const restore = (item) => {
    setPinned({ url: item.image, key: item.id });
    setLive(false);
    setResult({ ...item, imageKey: item.id });
    say(item.narration, { status: `Showing the scan from ${item.at}.` });
  };

  const backToLive = () => {
    gestureCaptureRef.current = false;
    setPinned(null);
    if (camera.state !== "ready") startCamera();
    say("Back to the live camera.", { voice: true });
  };

  const resumeLiveFromGesture = (via = "open palm") => {
    if (camera.state !== "ready") {
      if (via === "voice") {
        autoLiveRef.current = true;
        startCamera();
        say("Turning on the camera to resume live mode.");
      }
      return;
    }
    scanAbortRef.current?.abort();
    scanAbortRef.current = null;
    busyRef.current = false;
    setBusy(false);
    gestureCaptureRef.current = false;
    setPinned(null);
    resetTracker();
    setLive(true);
    say("Live mode resumed.", { status: `Live mode resumed via ${via}.` });
  };

  const rate = (helpful) => {
    if (!result?.scanId) return;
    setFeedback((f) => ({ ...f, [result.scanId]: helpful }));
    sendFeedback(result.scanId, helpful).catch(() => {});
    setAnnouncement((a) => ({ text: "Thanks for the feedback.", n: a.n + 1 }));
  };

  const speakSnippet = (text, obj = null) => {
    if (obj && getSettings().spatialAudio) {
      pingObject(obj, (live && liveOverlay ? liveOverlay : result)?.frame, { volume: 0.095 });
    }
    say(text, { status: text });
  };

  const setHudMode = (hudMode) => {
    updateSettings({ hudMode, showBoxes: hudMode === "all" || hudMode === "boxes" });
  };

  const toggleWake = () => {
    const next = !getSettings().wakeWord;
    updateSettings({ wakeWord: next });
    cue("toggle", getSettings());
    say(next ? `Wake word on. Say ${getSettings().wakePhrase}.` : "Wake word off.");
  };

  const toggleGestures = () => {
    const next = !getSettings().gestures;
    if (next && camera.state !== "ready") {
      say("Camera hand gestures need the camera to be ready first.", { tone: "warn" });
      return;
    }
    updateSettings({ gestures: next, gesturesDefaultOnV1: true });
    cue("toggle", getSettings());
    say(next ? "Hand gestures on. Close your fist to capture and describe, then open your palm to resume live mode." : "Hand gestures off.");
  };

  // ---- Unified NLU Intent Dispatcher (evaluates ALL n-best alternatives!) --------

  const executeIntent = useCallback((input) => {
    const intent = pickBestIntent(input);
    const h = handlersRef.current;
    const raw = intent.transcript || (Array.isArray(input) ? input[0] : input) || "";

    switch (intent.action) {
      case "describe":
        cue("toggle", getSettings());
        h.describe();
        break;
      case "activity":
        h.reportActivity();
        break;
      case "expression":
        h.reportExpression();
        break;
      case "head":
        h.reportHead();
        break;
      case "ask":
        cue("toggle", getSettings());
        h.say(`Checking: ${intent.value}.`, { status: `Asking: “${intent.value}”`, voice: false });
        h.describe({ question: intent.value });
        break;
      case "read_text":
        h.readText();
        break;
      case "repeat":
        h.replay();
        break;
      case "resume":
        h.resume?.();
        break;
      case "resume_live":
        h.resumeLive?.("voice");
        break;
      case "pause":
        speech.pause();
        break;
      case "stop":
        h.stop();
        break;
      case "live_on":
        h.live(true);
        break;
      case "live_off":
        h.live(false);
        break;
      case "tracking_on":
        if (!getSettings().activityTracking) h.toggleActivity();
        else h.say("Activity tracking is already on.");
        break;
      case "tracking_off":
        if (getSettings().activityTracking) h.toggleActivity();
        else h.say("Activity tracking is already off.");
        break;
      case "find":
        h.startFind(intent.value);
        break;
      case "find_cancel":
        h.clearFind();
        break;
      case "spatial": {
        const active = h.getActiveResult();
        h.say(composeSpatialQuery(intent.value, active?.objects, active?.frame));
        break;
      }
      case "sweep":
        h.playSweep();
        break;
      case "verbosity":
        h.verbosity(intent.value);
        break;
      case "volume":
        h.adjustVolume(intent.value);
        break;
      case "volume_set":
        h.setVolume(intent.value);
        break;
      case "slower":
        h.adjustRate(-0.1);
        break;
      case "faster":
        h.adjustRate(0.1);
        break;
      case "switch_camera":
        h.switchCamera();
        break;
      case "source_camera":
        h.backToLive();
        break;
      case "gestures_on":
        if (!getSettings().gestures) h.toggleGestures();
        break;
      case "gestures_off":
        if (getSettings().gestures) h.toggleGestures();
        break;
      case "radar_on":
        updateSettings({ showRadar: true });
        h.say("Spatial radar shown.");
        break;
      case "radar_off":
        updateSettings({ showRadar: false });
        h.say("Spatial radar hidden.");
        break;
      case "hud_mode":
        h.setHudMode(intent.value);
        h.say(`Overlay set to ${intent.value}.`);
        break;
      case "spatial_on":
        updateSettings({ spatialAudio: true });
        h.say("3D spatial audio on.");
        break;
      case "spatial_off":
        updateSettings({ spatialAudio: false });
        h.say("3D spatial audio off.");
        break;
      case "help":
        h.help();
        break;
      case "sleep":
        h.sleep?.();
        break;
      case "shutdown":
        h.shutdown?.();
        break;
      default:
        h.say(`I heard “${raw}”. Try asking what is happening, describe, read text, find cup, or any question.`, { tone: "warn" });
    }
  }, []);

  // ---- Always-on Wake Word hook --------------------------------------------------

  const wake = useWakeWord({
    enabled: settings.wakeWord && !listening,
    wakePhrase: settings.wakePhrase,
    lang: settings.speechLang || "en-GB",
    startDelayMs: 250,
    onWake: () => {
      voicePriorityRef.current = true;
      voiceQuietUntilRef.current = performance.now() + 8000;
      speech.stop();
      cue("wake", getSettings());
      setStatus({ tone: "loading", text: "Awake — speak your command now…" });
    },
    onCommand: (alternatives) => {
      voicePriorityRef.current = false;
      voiceQuietUntilRef.current = 0;
      executeIntent(alternatives);
    },
    onError: (msg) => {
      voicePriorityRef.current = false;
      voiceQuietUntilRef.current = 0;
      updateSettings({ wakeWord: false });
      say(msg, { tone: "warn" });
    },
  });

  useEffect(() => {
    const active = listening || wake.state === "awake";
    voicePriorityRef.current = active;
    if (!active) voiceQuietUntilRef.current = 0;
  }, [listening, wake.state]);

  // ---- MediaPipe Camera Hand Gestures --------------------------------------------

  const { status: gestureStatus, gestureState } = useHandGestures({
    enabled: settings.gestures,
    videoRef,
    activeCamera: gestureCameraActive,
    resumeLiveArmed: Boolean(pinned),
    onGesture: (action, label) => {
      const h = handlersRef.current;
      cue("gesture", getSettings());
      setStatus({ tone: "ok", text: `Gesture: ${label}` });
      if (action === "resume_live") {
        h.resumeLive();
      } else if (action === "stop") {
        if (gestureCaptureRef.current) h.resumeLive();
        else h.stop();
      } else if (action === "describe") {
        gestureCaptureRef.current = true;
        h.describe();
      } else if (action === "read_text") h.readText();
      else if (action === "repeat") h.replay();
      else if (action === "voice") h.voice();
      else if (action === "toggle_live") h.toggleLive();
      else if (action === "sweep") h.playSweep();
      else if (action === "toggle_verbosity") h.toggleVerbosity();
    },
    onError: (msg) => say(msg, { tone: "warn", voice: false }),
  });

  // ---- Touch Gestures on Viewfinder ----------------------------------------------

  const touchHandlers = useTouchGestures({
    enabled: settings.touchGestures,
    onDescribe: () => handlersRef.current.describe?.(),
    onReadText: () => handlersRef.current.readText?.(),
    onRepeat: () => handlersRef.current.replay?.(),
    onStop: () => handlersRef.current.stop?.(),
    onToggleLive: () => handlersRef.current.toggleLive?.(),
    onVoice: () => handlersRef.current.voice?.(),
  });

  // ---- Live Object & Movement Tracking loop (backend SceneTracker) ---------------
  // Self-scheduling `setTimeout` loop (rather than `setInterval`) so slow inference frames never
  // stack overlapping requests; subtracts elapsed time to maintain the user's `liveInterval` cadence.

  useEffect(() => {
    if (!live) return;
    let cancelled = false;
    let timer;
    const tick = async () => {
      if (cancelled) return;
      const started = performance.now();
      if (!busyRef.current) {
        const capture = captureVideoFast(videoRef.current);
        if (capture) {
          try {
            const data = await analyze({
              image: capture.image,
              tasks: ["objects"],
              live: true,
              timeoutMs: 12000,
            });
            if (cancelled) return;
            const objects = Array.isArray(data.objects) ? data.objects : [];
            const events = Array.isArray(data.events) ? data.events : [];
            const depth_grid = Array.isArray(data.depth_grid) ? data.depth_grid : [];
            const frame = data.frame ?? capture.frame;
            setLiveOverlay({ objects, text: [], depth_grid, frame });

            const s = getSettings();
            const voiceActive = voicePriorityRef.current || performance.now() < voiceQuietUntilRef.current;
            if (findTarget) {
              const target = findMatchingObject(findTarget, objects, frame);
              if (target) {
                if (s.spatialAudio && !voiceActive) guidePing(target, frame);
                const now = performance.now();
                if (!voiceActive && now - lastFindSpeakRef.current > 2500) {
                  lastFindSpeakRef.current = now;
                  const w = position(target.box, frame, target.position);
                  const msg = `${target.label} at ${w.clock}, ${w.shortPhrase}`;
                  setLiveLine(msg);
                  if (s.speak) speech.speak(msg, { rate: voiceRate(s), volume: voiceVolume(s), voiceURI: s.voiceURI, interrupt: false, queue: false });
                }
              }
            } else {
              const change = composeChange(events, objects, frame);
              if (change) {
                const isUrgent = change.startsWith("Warning:");
                const hasNew = events.some((e) => e.type === "new");
                pushActivity({ action: events[0]?.type || "change", label: change, spoken: change, urgent: isUrgent, source: "tracker" });
                setAnnouncement((a) => ({ text: change, n: a.n + 1 }));
                lastSpokenRef.current = change;
                if (canSpeakAmbient({ critical: isUrgent, allowQueue: hasNew && !isUrgent })) {
                  cue(isUrgent ? "hazard" : "change", s);
                  if (s.spatialAudio && objects[0]) pingObject(objects[0], frame, { volume: isUrgent ? 0.11 : 0.065 });
                  if (s.speak) {
                    speech.speak(change, {
                      rate: voiceRate(s),
                      volume: voiceVolume(s),
                      voiceURI: s.voiceURI,
                      interrupt: isUrgent,
                      queue: hasNew && !isUrgent,
                    });
                  }
                }
              }
            }
          } catch (error) {
            if (cancelled) return;
            if (error.offline) {
              setLive(false);
              say(error.message, { tone: "error" });
              return;
            }
          }
        }
      }
      if (!cancelled) {
        const elapsed = performance.now() - started;
        const targetMs = Math.max(0.2, getSettings().liveInterval) * 1000;
        // Clamp minimum gap to 80 ms to yield the main thread between rapid consecutive frames.
        timer = setTimeout(tick, Math.max(80, targetMs - elapsed));
      }
    };
    tick();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [live, findTarget, say, pushActivity, canSpeakAmbient]);

  // ---- Push-to-Talk Voice Command (V key / button) -------------------------------
  // Reuses the active Wake Word mic instead of spawning a conflicting SpeechRecognition!

  useEffect(() => {
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) return;
    const recognition = new Recognition();
    recognition.lang = settings.speechLang === "auto" ? navigator.language || "en-GB" : settings.speechLang || "en-GB";
    recognition.interimResults = false;
    recognition.maxAlternatives = 5;
    recognition.onresult = (event) => {
      const alternatives = [...(event.results[0] || [])].map((alt) => (alt.transcript || "").trim()).filter(Boolean);
      setListening(false);
      if (alternatives.length) handlersRef.current.executeIntent?.(alternatives);
    };
    recognition.onerror = (event) => {
      setListening(false);
      if (event.error !== "aborted" && event.error !== "no-speech") {
        handlersRef.current.say?.("Voice commands did not work. Allow mic access or use keyboard/buttons.", { tone: "warn" });
      }
    };
    recognition.onend = () => setListening(false);
    recognitionRef.current = recognition;
    return () => recognition.abort();
  }, [settings.speechLang]);

  const toggleListening = () => {
    // If always-on wake word is active, just trigger its awake window cleanly (zero mic fighting!)
    if (settings.wakeWord && wake.state === "listening") {
      voicePriorityRef.current = true;
      voiceQuietUntilRef.current = performance.now() + 8000;
      speech.stop();
      cue("wake", getSettings());
      setStatus({ tone: "loading", text: "Awake — speak your command now…" });
      wake.triggerAwake();
      return;
    }
    const recognition = recognitionRef.current;
    if (!recognition) return;
    if (listening) {
      recognition.stop();
      voicePriorityRef.current = false;
      voiceQuietUntilRef.current = 0;
      setListening(false);
      return;
    }
    voicePriorityRef.current = true;
    voiceQuietUntilRef.current = performance.now() + 8000;
    speech.stop();
    cue("toggle", getSettings());
    setStatus({ tone: "loading", text: "Listening for a command…" });
    try {
      recognition.start();
      setListening(true);
    } catch {
      voicePriorityRef.current = false;
      voiceQuietUntilRef.current = 0;
      setListening(false);
    }
  };

  // ---- Keyboard ------------------------------------------------------------------
  // Mirror latest closures into `handlersRef` every render so long-lived event listeners
  // (keyboard, wake word, MediaPipe gestures, touch) always call fresh state without re-binding.

  useEffect(() => {
    handlersRef.current = {
      describe,
      readText,
      replay,
      stop,
      help: speakHelp,
      say,
      startCamera: () => startCamera(),
      backToLive,
      resumeLive: resumeLiveFromGesture,
      resume: () => {
        if (paused) speech.resume();
        else if (pinned || !live) resumeLiveFromGesture("voice");
        else speech.resume();
      },
      togglePause,
      toggleVerbosity,
      verbosity: setVerbosity,
      live: (on) => (on !== live ? toggleLive() : undefined),
      toggleLive,
      toggleActivity,
      reportActivity,
      reportExpression,
      reportHead,
      toggleWake,
      toggleGestures,
      playSweep,
      startFind,
      clearFind,
      adjustRate,
      adjustVolume,
      setVolume,
      setHudMode,
      voice: toggleListening,
      switchCamera,
      executeIntent,
      // `sleep` silently stops speech, aborts scans, kills camera tracks, and returns to WakeScreen.
      sleep: () => {
        speech.stop();
        scanAbortRef.current?.abort();
        stopCamera();
        setLive(false);
        onSleep?.();
      },
      // `shutdown` performs the same teardown as `sleep`, plus plays a cue and speaks "Shutting down."
      // without calling `speech.stop()` beforehand so the confirmation is heard across unmount.
      shutdown: () => {
        const s = getSettings();
        scanAbortRef.current?.abort();
        stopCamera();
        setLive(false);
        cue("toggle", s);
        if (s.speak) {
          speech.speak("Shutting down.", { rate: voiceRate(s), volume: voiceVolume(s), voiceURI: s.voiceURI, interrupt: true });
        }
        onSleep?.();
      },
      getActiveResult: () => (live && liveOverlay ? liveOverlay : result),
      openHelp: () => setDialog("help"),
    };
  });

  // Global keyboard shortcuts (suppressed when modifiers are held, a modal <dialog> is open,
  // or focus sits in a text input / Space sits on an interactive control).
  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.defaultPrevented || event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
      if (document.querySelector("dialog[open]")) return;
      const target = event.target;
      if (isTextEntry(target)) return;
      const h = handlersRef.current;
      const key = event.key.toLowerCase();
      if (event.key === " ") {
        if (isInteractive(target)) return;
        event.preventDefault();
        h.describe();
        return;
      }
      const actions = {
        d: h.describe,
        r: h.readText,
        a: h.replay,
        p: h.togglePause,
        s: h.stop,
        escape: h.stop,
        l: h.toggleLive,
        t: h.toggleActivity,
        w: h.toggleWake,
        g: h.toggleGestures,
        e: h.playSweep,
        o: h.toggleVerbosity,
        v: h.voice,
        c: h.switchCamera,
        h: h.help,
        "?": h.openHelp,
      };
      const action = actions[key];
      if (action) {
        event.preventDefault();
        action();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  // ---- Activation greeting / one-breath command from WakeScreen ------------------

  useEffect(() => {
    if (greetedRef.current) return;
    if (pendingCommandRef.current) {
      // Wait for camera if it's still starting so "Hi Scene Voice, describe" sees live video
      if (camera.state === "idle" || camera.state === "starting") return;
      const t = setTimeout(() => {
        if (greetedRef.current) return;
        greetedRef.current = true;
        const cmd = pendingCommandRef.current;
        pendingCommandRef.current = null;
        if (cmd) handlersRef.current.executeIntent?.(cmd);
      }, 150);
      return () => clearTimeout(t);
    }
    const t = setTimeout(() => {
      if (greetedRef.current) return;
      greetedRef.current = true;
      const gOn = getSettings().gestures;
      say(
        gOn ? "Started. Live mode and hand gestures are on." : "Started. Live mode is on.",
        {
          status: "Started. Live mode and gestures active — say “Hi Scene Voice” followed by a command, or press Space.",
        }
      );
    }, 150);
    return () => clearTimeout(t);
  }, [camera.state, say]);

  const finishWelcome = (withGuide) => {
    updateSettings({ onboarded: true });
    setDialog(null);
    if (withGuide) say(WELCOME_SPOKEN, { status: "Welcome. Say “Hi Scene Voice” anytime." });
  };

  // ---- Render --------------------------------------------------------------------

  const currentKey = pinned?.key ?? null;
  const overlay = live && liveOverlay ? liveOverlay : result && result.imageKey === currentKey ? result : null;
  const activeDetails = live && liveOverlay ? { ...liveOverlay, text: liveOverlay.text || [] } : result;
  const sessionStats = (() => {
    const rated = Object.values(feedback);
    return {
      scans: session.scans,
      avgMs: session.scans ? session.totalMs / session.scans : 0,
      rated: rated.length,
      helpful: rated.filter(Boolean).length,
    };
  })();

  return (
    <>
      <TopBar
        health={health}
        wakeState={wake.state}
        micLevel={wake.micLevel}
        onToggleWake={toggleWake}
        onSleep={onSleep ? () => handlersRef.current.sleep?.() : undefined}
        onHelp={() => setDialog("help")}
        onSettings={() => setDialog("settings")}
      />

      <main className="mx-auto grid w-full max-w-[1440px] flex-1 items-start gap-4 px-4 pb-32 pt-4 sm:gap-6 sm:px-6 sm:pt-6 lg:grid-cols-[minmax(0,1.55fr)_minmax(380px,1fr)] lg:pb-10">
        <div className="flex min-w-0 flex-col gap-4 sm:gap-6">
          <Viewfinder
            videoRef={videoRef}
            imgRef={imgRef}
            camera={camera}
            onRetryCamera={() => startCamera()}
            onSwitchCamera={switchCamera}
            frozen={pinned}
            onBackToLive={backToLive}
            overlay={overlay}
            hudMode={settings.hudMode}
            onHudModeChange={setHudMode}
            highlight={highlight}
            findTarget={findTarget}
            gestureState={gestureState}
            gestureStatus={gestureStatus}
            poseState={poseState}
            motionState={motionState}
            expressionState={expressionState}
            activityStatus={activityStatus}
            touchHandlers={touchHandlers}
            busy={busy}
            live={live}
          />
          <ControlDock
            busy={busy}
            busyLabel={`Analysing${elapsed ? ` · ${elapsed} s` : "…"}`}
            onDescribe={() => describe()}
            onReadText={readText}
            onReplay={replay}
            onTogglePause={togglePause}
            speaking={speaking}
            paused={paused}
            onStop={stop}
            live={live}
            onToggleLive={toggleLive}
            liveAvailable={camera.state === "ready"}
            listening={listening}
            onVoice={toggleListening}
            voiceSupported={voiceSupported}
            wakeState={wake.state}
            wakeEnabled={settings.wakeWord}
            onToggleWake={toggleWake}
            wakeInterim={wake.interim}
            wakeLastHeard={wake.lastHeard}
            micLevel={wake.micLevel}
            activityEnabled={settings.activityTracking}
            onToggleActivity={toggleActivity}
            gesturesEnabled={settings.gestures}
            onToggleGestures={toggleGestures}
            findTarget={findTarget}
            onClearFind={clearFind}
            verbosity={settings.verbosity}
            onVerbosity={setVerbosity}
          />
        </div>

        <div className="flex min-w-0 flex-col gap-4 sm:gap-6">
          <NarrationCard
            result={result}
            status={status}
            speaking={speaking}
            paused={paused}
            liveLine={live || settings.activityTracking ? liveLine : ""}
            feedback={result?.scanId ? feedback[result.scanId] : undefined}
            onFeedback={rate}
          />
          {settings.showRadar && <RadarWidget result={activeDetails} findTarget={findTarget} />}
          <InsightTabs
            result={activeDetails}
            history={history}
            activityLog={activityLog}
            onHighlight={setHighlight}
            onSpeak={speakSnippet}
            onRestore={restore}
          />
          <PipelineCard health={health} result={result} session={sessionStats} />
        </div>
      </main>

      <footer className="mx-auto w-full max-w-[1440px] px-4 pb-36 sm:px-6 lg:pb-8">
        <div className="flex flex-col gap-2 border-t border-line pt-5 text-sm text-fg-3 md:flex-row md:items-center md:justify-between">
          <p>SceneVoice is an information aid, not a mobility aid. AI results can be wrong, so check anything important.</p>
          <p className="font-semibold">HCI &amp; Computer Graphics · BSCS-14 C · Nadeem Mushtaq, Muhammad Bilal Tariq, Monis Ahmad</p>
        </div>
      </footer>

      {/* Screen-reader live region: alternating a trailing zero-width space forces assistive tech
          to re-announce repeated identical messages (e.g. pressing Repeat twice). */}
      <div aria-live="polite" aria-atomic="true" className="sr-only">
        {announcement.text}
        {announcement.n % 2 ? "\u200b" : ""}
      </div>

      <SettingsDialog open={dialog === "settings"} onClose={() => setDialog(null)} />
      <HelpDialog
        open={dialog === "help"}
        onClose={() => setDialog(null)}
        onSpeakHelp={() => {
          setDialog(null);
          speakHelp();
        }}
      />
      <WelcomeDialog open={dialog === "welcome"} onStart={() => finishWelcome(true)} onClose={() => finishWelcome(false)} />
    </>
  );
}
