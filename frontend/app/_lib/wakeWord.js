"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { isEchoOfSpeech, matchWakeWord } from "./intents";
import { clearSpeechEcho, getSpeechEchoInfo } from "./speech";

const COMMAND_WINDOW_MS = 8000;
const ECHO_COOLDOWN_MS = 250;

/**
 * Always-on hands-free Wake Word listener with live mic-level diagnostics.
 * Key fixes over v3.0:
 *   - Fuzzy phonetic wake matching across Pakistani/British/Indian/US English accents
 *   - Immune to Chrome's stuck speechSynthesis.speaking bug
 *   - Clears echo memory immediately on wake so follow-up commands are never swallowed
 *   - Sends ALL SpeechRecognition alternatives (n-best) to the NLU dispatcher
 *   - Fast 120 ms auto-restart on Chrome's 60 s idle disconnects
 *   - Real-time AudioContext RMS mic meter so users can confirm the mic hears them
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

  const enabledRef = useRef(enabled);
  const phraseRef = useRef(wakePhrase);
  const onWakeRef = useRef(onWake);
  const onCommandRef = useRef(onCommand);
  const onErrorRef = useRef(onError);
  const awakeUntilRef = useRef(0);
  const awakeTimerRef = useRef(null);
  const recognitionRef = useRef(null);
  const restartTimerRef = useRef(null);
  const errorBackoffRef = useRef(150);
  const stoppedRef = useRef(false);
  const lastWakeFireRef = useRef(0);

  useEffect(() => {
    enabledRef.current = enabled;
    phraseRef.current = wakePhrase;
    onWakeRef.current = onWake;
    onCommandRef.current = onCommand;
    onErrorRef.current = onError;
  }, [enabled, wakePhrase, onWake, onCommand, onError]);

  const enterAwake = useCallback(() => {
    clearSpeechEcho(); // never drop the user's very next command as echo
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

  // Optional live RMS mic meter (visual confirmation that mic actually picks up voice)
  useEffect(() => {
    if (!enabled || typeof window === "undefined" || !navigator.mediaDevices?.getUserMedia) {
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
          setMicLevel(Math.min(1, rms * 5.2));
        };
        rafId = requestAnimationFrame(tick);
      })
      .catch(() => {
        // SpeechRecognition will surface permission errors directly
      });

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      stream?.getTracks().forEach((t) => t.stop());
      ctx?.close?.().catch(() => {});
    };
  }, [enabled]);

  // Continuous SpeechRecognition wake-word & command loop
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
        setInterim("");
      }, 0);
      return () => clearTimeout(t);
    }

    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) {
      const t = setTimeout(() => setState("unsupported"), 0);
      return () => clearTimeout(t);
    }

    stoppedRef.current = false;
    const recognition = new Recognition();
    recognition.lang = lang === "auto" ? navigator.language || "en-GB" : lang;
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 5;
    recognitionRef.current = recognition;

    const scheduleRestart = (isError = false) => {
      if (stoppedRef.current || !enabledRef.current) return;
      clearTimeout(restartTimerRef.current);
      const delay = isError ? errorBackoffRef.current : 120;
      if (isError) errorBackoffRef.current = Math.min(3000, errorBackoffRef.current * 1.6);
      restartTimerRef.current = setTimeout(() => {
        if (stoppedRef.current || !enabledRef.current) return;
        try {
          recognition.start();
        } catch {
          // already starting/active
        }
      }, delay);
    };

    recognition.onstart = () => {
      errorBackoffRef.current = 150;
      if (performance.now() < awakeUntilRef.current) setState("awake");
      else setState("listening");
    };

    recognition.onresult = (event) => {
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i];
        const alternatives = [...result].map((alt) => (alt.transcript || "").trim()).filter(Boolean);
        const top = alternatives[0] || "";
        if (!top) continue;

        const now = performance.now();
        const echo = getSpeechEchoInfo();
        const inEchoWindow = echo.speaking || now - echo.endedAt < ECHO_COOLDOWN_MS;
        const lowerTop = top.toLowerCase();
        const isAwake = now < awakeUntilRef.current;

        // Always allow direct barge-in ("stop", "quiet", "pause") or the wake word itself!
        const wakeHit = alternatives
          .map((alt) => matchWakeWord(alt, phraseRef.current))
          .find((m) => m.woke);

        if (inEchoWindow && !wakeHit) {
          const isBargeIn = /\b(stop|quiet|silence|pause)\b/.test(lowerTop) && top.split(/\s+/).length <= 3;
          if (isBargeIn) {
            setLastHeard(top);
            setInterim("");
            onCommandRef.current?.([top]);
            return;
          }
          if (isEchoOfSpeech(top, echo.lastText)) continue;
        }

        if (!result.isFinal) {
          setInterim(top);
          // Instant wake chime as soon as interim text hits the wake word (with debounce)
          if (wakeHit && !wakeHit.command && !isAwake && now - lastWakeFireRef.current > 1200) {
            lastWakeFireRef.current = now;
            setLastHeard(top);
            enterAwake();
            onWakeRef.current?.();
          }
          continue;
        }

        setInterim("");
        setLastHeard(top);

        if (wakeHit) {
          if (wakeHit.command && wakeHit.command.length >= 2) {
            exitAwake();
            const cmds = alternatives
              .map((alt) => matchWakeWord(alt, phraseRef.current).command)
              .filter(Boolean);
            onCommandRef.current?.(cmds.length ? cmds : [wakeHit.command]);
          } else if (now - lastWakeFireRef.current > 900) {
            lastWakeFireRef.current = now;
            enterAwake();
            onWakeRef.current?.();
          }
        } else if (isAwake) {
          exitAwake();
          onCommandRef.current?.(alternatives);
        }
      }
    };

    recognition.onerror = (event) => {
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        stoppedRef.current = true;
        setState("error");
        onErrorRef.current?.("Microphone access is blocked. Click the mic icon in your browser address bar, allow it, then press W.");
        return;
      }
      if (event.error === "audio-capture") {
        stoppedRef.current = true;
        setState("error");
        onErrorRef.current?.("No microphone was found. Connect a mic or use keyboard/touch controls.");
        return;
      }
      if (event.error !== "no-speech" && event.error !== "aborted") {
        scheduleRestart(true);
      }
    };

    recognition.onend = () => {
      if (!stoppedRef.current && enabledRef.current) scheduleRestart(false);
    };

    let startTimer = null;
    if (startDelayMs > 0) {
      startTimer = setTimeout(() => {
        if (stoppedRef.current || !enabledRef.current) return;
        try {
          recognition.start();
        } catch {
          scheduleRestart(true);
        }
      }, startDelayMs);
    } else {
      try {
        recognition.start();
      } catch {
        scheduleRestart(true);
      }
    }

    return () => {
      stoppedRef.current = true;
      clearTimeout(startTimer);
      clearTimeout(restartTimerRef.current);
      clearTimeout(awakeTimerRef.current);
      try {
        recognition.abort();
      } catch {
        // ignore
      }
    };
  }, [enabled, lang, retryKey, startDelayMs, enterAwake, exitAwake]);

  return { state, lastHeard, interim, micLevel, triggerAwake: enterAwake };
}
