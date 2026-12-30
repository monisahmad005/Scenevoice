"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { isEchoOfSpeech, matchWakeWord } from "./intents";
import { clearSpeechEcho, getSpeechEchoInfo } from "./speech";
import { isBargeInCommand } from "./voiceArbiter";

const COMMAND_WINDOW_MS = 8000;
const ECHO_COOLDOWN_MS = 450;
const STITCH_WINDOW_MS = 2200; // stitch slow pauses like "hi scene" ... "voice"
const CONFLICT_RELEASE_MS = 5500; // auto-release passive RMS meter if voice arrives but STT never responds
// Note: COMMAND_WINDOW_MS keeps the post-wake quiet window open 8 s for follow-up commands;
// ECHO_COOLDOWN_MS guards against trailing speaker echo after TTS ends (only barge-in passes).
// Web Speech runs with continuous=true, interimResults=true, maxAlternatives=5 (for pickBestIntent),
// 180 ms normal restart delay, and exponential error backoff 200 ms -> 3000 ms (x1.5).

/**
 * Always-on hands-free Wake Word listener with self-healing SpeechRecognition:
 *   - Instantiates a fresh SpeechRecognition object on every restart (fixes Chrome dead-loop bug)
 *   - Falls back from unsupported locales (e.g. en-PK) to en-US automatically
 *   - Surfaces real STT errors ("network", "service-not-allowed", etc.) instead of hiding them
 *   - Auto-releases passive getUserMedia meter if Windows/Bluetooth driver conflicts with STT
 *   - Stitches short split utterances ("hi scene" -> "voice") within 2.2 s
 */
export function useWakeWord({
  enabled,
  wakePhrase = "hi scene voice",
  lang = "en-GB",
  retryKey = 0,
  startDelayMs = 0,
  onWake,
  onCommand,
  onError,
}) {
  const [state, setState] = useState("off"); // off | listening | awake | error | unsupported
  const [lastHeard, setLastHeard] = useState("");
  const [interim, setInterim] = useState("");
  const [micLevel, setMicLevel] = useState(0);
  const [sttActive, setSttActive] = useState(false);
  const [sttError, setSttError] = useState("");
  const [meterDisabled, setMeterDisabled] = useState(false);

  const enabledRef = useRef(enabled);
  const phraseRef = useRef(wakePhrase);
  const onWakeRef = useRef(onWake);
  const onCommandRef = useRef(onCommand);
  const onErrorRef = useRef(onError);
  const awakeUntilRef = useRef(0);
  const awakeTimerRef = useRef(null);
  const recognitionRef = useRef(null);
  const restartTimerRef = useRef(null);
  const errorBackoffRef = useRef(200);
  const stoppedRef = useRef(false);
  const lastWakeFireRef = useRef(0);
  const lastResultAtRef = useRef(0);
  const activeVoiceSinceRef = useRef(0);
  const prevShortUtteranceRef = useRef({ text: "", at: 0 });
  const activeLangRef = useRef(lang === "auto" ? "" : lang);

  useEffect(() => {
    enabledRef.current = enabled;
    phraseRef.current = wakePhrase;
    onWakeRef.current = onWake;
    onCommandRef.current = onCommand;
    onErrorRef.current = onError;
  }, [enabled, wakePhrase, onWake, onCommand, onError]);

  useEffect(() => {
    activeLangRef.current = lang === "auto" ? "" : lang;
  }, [lang]);

  const enterAwake = useCallback(() => {
    clearSpeechEcho();
    awakeUntilRef.current = performance.now() + COMMAND_WINDOW_MS;
    setState("awake");
    setInterim("");
    clearTimeout(awakeTimerRef.current);
    awakeTimerRef.current = setTimeout(() => {
      awakeUntilRef.current = 0;
      if (enabledRef.current && !stoppedRef.current) setState("listening");
    }, COMMAND_WINDOW_MS);
  }, []);

  const exitAwake = useCallback(() => {
    awakeUntilRef.current = 0;
    clearTimeout(awakeTimerRef.current);
    if (enabledRef.current && !stoppedRef.current) setState("listening");
  }, []);

  // Passive RMS mic meter (uses unprocessed audio so Windows/Bluetooth drivers are less likely to fight STT).
  // Automatically releases itself if voice energy is detected for >5.5 s with zero SpeechRecognition results.
  useEffect(() => {
    if (!enabled || meterDisabled || typeof window === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      const t = setTimeout(() => setMicLevel(0), 0);
      return () => clearTimeout(t);
    }
    let cancelled = false;
    let rafId = 0;
    let stream = null;
    let ctx = null;
    let lastDraw = 0;

    navigator.mediaDevices
      .getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }, video: false })
      .then((s) => {
        if (cancelled) {
          s.getTracks().forEach((t) => t.stop());
          return;
        }
        stream = s;
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return;
        ctx = new AudioCtx();
        const src = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 256;
        src.connect(analyser);
        const bins = new Uint8Array(analyser.frequencyBinCount);
        const tick = () => {
          if (cancelled) return;
          rafId = requestAnimationFrame(tick);
          const now = performance.now();
          if (now - lastDraw < 110) return;
          lastDraw = now;
          analyser.getByteTimeDomainData(bins);
          let sum = 0;
          for (let i = 0; i < bins.length; i += 1) {
            const v = (bins[i] - 128) / 128;
            sum += v * v;
          }
          const rms = Math.sqrt(sum / bins.length);
          const level = Math.min(1, rms * 5.2);
          setMicLevel(level);

          // Conflict watchdog: if loud voice keeps arriving with zero STT transcripts ever received,
          // release getUserMedia so SpeechRecognition gets exclusive access to the mic!
          if (level > 0.16 && lastResultAtRef.current === 0) {
            if (!activeVoiceSinceRef.current) activeVoiceSinceRef.current = now;
            else if (now - activeVoiceSinceRef.current > CONFLICT_RELEASE_MS) {
              setMeterDisabled(true);
            }
          }
        };
        rafId = requestAnimationFrame(tick);
      })
      .catch(() => {
        // SpeechRecognition surfaces permission errors directly
      });

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      stream?.getTracks().forEach((t) => t.stop());
      ctx?.close?.().catch(() => {});
    };
  }, [enabled, meterDisabled, retryKey]);

  // Self-healing continuous SpeechRecognition loop (fresh instance on every restart!)
  useEffect(() => {
    if (typeof window === "undefined") return;
    if (!enabled) {
      stoppedRef.current = true;
      clearTimeout(restartTimerRef.current);
      clearTimeout(awakeTimerRef.current);
      try {
        recognitionRef.current?.abort();
      } catch {
        // ignore
      }
      recognitionRef.current = null;
      const t = setTimeout(() => {
        setState("off");
        setSttActive(false);
        setInterim("");
      }, 0);
      return () => clearTimeout(t);
    }

    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) {
      const t = setTimeout(() => {
        setState("unsupported");
        setSttError("Use Google Chrome or Microsoft Edge for voice wake word.");
      }, 0);
      return () => clearTimeout(t);
    }

    stoppedRef.current = false;
    lastResultAtRef.current = 0;
    activeVoiceSinceRef.current = 0;

    const scheduleRestart = (isError = false, customDelay = null) => {
      if (stoppedRef.current || !enabledRef.current) return;
      clearTimeout(restartTimerRef.current);
      const delay = customDelay ?? (isError ? errorBackoffRef.current : 180);
      if (isError && customDelay == null) errorBackoffRef.current = Math.min(3000, errorBackoffRef.current * 1.5);
      restartTimerRef.current = setTimeout(() => {
        if (stoppedRef.current || !enabledRef.current) return;
        spawnRecognition();
      }, delay);
    };

    const spawnRecognition = () => {
      if (stoppedRef.current || !enabledRef.current) return;
      try {
        recognitionRef.current?.abort();
      } catch {
        // ignore
      }

      const recognition = new Recognition();
      recognition.lang = activeLangRef.current || navigator.language || "en-US";
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.maxAlternatives = 5;
      recognitionRef.current = recognition;

      recognition.onstart = () => {
        errorBackoffRef.current = 200;
        setSttActive(true);
        setSttError("");
        if (performance.now() < awakeUntilRef.current) setState("awake");
        else setState("listening");
      };

      recognition.onresult = (event) => {
        lastResultAtRef.current = performance.now();
        setSttError("");
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const result = event.results[i];
          const alternatives = [...result].map((alt) => (alt.transcript || "").trim()).filter(Boolean);
          const top = alternatives[0] || "";
          if (!top) continue;

          const now = performance.now();
          const echo = getSpeechEchoInfo();
          const inEchoWindow = echo.speaking || now - echo.endedAt < ECHO_COOLDOWN_MS;
          const isAwake = now < awakeUntilRef.current;

          // Build stitched candidates (e.g. previous "hi scene" + current "voice")
          const prev = prevShortUtteranceRef.current;
          const canStitch = prev.text && now - prev.at <= STITCH_WINDOW_MS;
          const expanded = canStitch ? [...alternatives, ...alternatives.map((a) => `${prev.text} ${a}`)] : alternatives;

          const wakeHit = expanded
            .map((alt) => matchWakeWord(alt, phraseRef.current))
            .find((m) => m.woke);

          if (inEchoWindow && !wakeHit) {
            if (!isEchoOfSpeech(top, echo.lastText) && isBargeInCommand(top)) {
              setLastHeard(top);
              setInterim("");
              onCommandRef.current?.([top]);
              return;
            }
            if (isEchoOfSpeech(top, echo.lastText)) continue;
          }

          if (!result.isFinal) {
            setInterim(top);
            // Fire bare wake-ups early from interim text (1.1 s debounce) for snappier response,
            // while wake+command phrases wait for isFinal so the trailing command isn't truncated.
            if (wakeHit && !wakeHit.command && !isAwake && now - lastWakeFireRef.current > 1100) {
              lastWakeFireRef.current = now;
              prevShortUtteranceRef.current = { text: "", at: 0 };
              setLastHeard(top);
              enterAwake();
              onWakeRef.current?.();
            }
            continue;
          }

          setInterim("");
          setLastHeard(top);

          if (wakeHit) {
            prevShortUtteranceRef.current = { text: "", at: 0 };
            if (wakeHit.command && wakeHit.command.length >= 2) {
              exitAwake();
              const cmds = expanded
                .map((alt) => matchWakeWord(alt, phraseRef.current).command)
                .filter(Boolean);
              onCommandRef.current?.(cmds.length ? cmds : [wakeHit.command]);
            } else if (now - lastWakeFireRef.current > 900) {
              lastWakeFireRef.current = now;
              enterAwake();
              onWakeRef.current?.();
            }
          } else if (isAwake) {
            prevShortUtteranceRef.current = { text: "", at: 0 };
            exitAwake();
            onCommandRef.current?.(alternatives);
          } else if (top.split(/\s+/).length <= 3) {
            // Buffer short final fragments (e.g. "hi scene") so a paused "voice" can stitch within STITCH_WINDOW_MS.
            prevShortUtteranceRef.current = { text: top, at: now };
          } else {
            prevShortUtteranceRef.current = { text: "", at: 0 };
          }
        }
      };

      recognition.onerror = (event) => {
        const code = event.error;
        if (code === "not-allowed" || code === "service-not-allowed") {
          stoppedRef.current = true;
          setSttActive(false);
          setState("error");
          const msg = "Microphone access is blocked. Allow microphone permission in your browser, then tap the mic.";
          setSttError(msg);
          onErrorRef.current?.(msg);
          return;
        }
        if (code === "audio-capture") {
          stoppedRef.current = true;
          setSttActive(false);
          setState("error");
          const msg = "No microphone could be captured by speech recognition.";
          setSttError(msg);
          onErrorRef.current?.(msg);
          return;
        }
        if (code === "language-not-supported" && activeLangRef.current !== "en-US") {
          // Automatically fall back to widely supported en-US
          activeLangRef.current = "en-US";
          setSttError("Accent unsupported — switched to en-US.");
          scheduleRestart(true, 150);
          return;
        }
        if (code === "network") {
          setSttActive(false);
          setSttError("Speech service network error — check internet (or use Chrome/Edge).");
          scheduleRestart(true, 1500);
          return;
        }
        if (code === "no-speech" || code === "aborted") {
          return;
        }
        setSttError(`Speech error: ${code}`);
        scheduleRestart(true);
      };

      recognition.onend = () => {
        if (recognitionRef.current !== recognition) return;
        setSttActive(false);
        if (!stoppedRef.current && enabledRef.current) scheduleRestart(false);
      };

      try {
        recognition.start();
      } catch {
        scheduleRestart(true, 350);
      }
    };

    const startTimer = setTimeout(spawnRecognition, Math.max(0, startDelayMs));

    return () => {
      stoppedRef.current = true;
      clearTimeout(startTimer);
      clearTimeout(restartTimerRef.current);
      clearTimeout(awakeTimerRef.current);
      try {
        recognitionRef.current?.abort();
      } catch {
        // ignore
      }
      recognitionRef.current = null;
    };
  }, [enabled, lang, retryKey, startDelayMs, meterDisabled, enterAwake, exitAwake]);

  return { state, lastHeard, interim, micLevel, sttActive, sttError, meterDisabled, triggerAwake: enterAwake };
}
