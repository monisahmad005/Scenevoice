"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { isEchoOfSpeech, matchWakeWord } from "./intents";
import { getSpeechEchoInfo } from "./speech";

const COMMAND_WINDOW_MS = 6500;
const ECHO_COOLDOWN_MS = 650;

/**
 * Always-on hands-free Wake Word listener built on continuous Web SpeechRecognition.
 * Features:
 *   - One-breath commands: "Hey SceneVoice, read text"
 *   - Two-step wake word:  "Hey SceneVoice" -> chime -> 6.5 s command window
 *   - Echo guard: ignores self-transcribed TTS except explicit stop/quiet barge-in
 *   - Auto-restart with exponential backoff on Chrome's silent idle disconnects
 */
export function useWakeWord({ enabled, wakePhrase = "hey scenevoice", onWake, onCommand, onError }) {
  const [state, setState] = useState("off"); // off | listening | awake | error | unsupported
  const [lastHeard, setLastHeard] = useState("");
  const enabledRef = useRef(enabled);
  const phraseRef = useRef(wakePhrase);
  const onWakeRef = useRef(onWake);
  const onCommandRef = useRef(onCommand);
  const onErrorRef = useRef(onError);
  const awakeUntilRef = useRef(0);
  const awakeTimerRef = useRef(null);
  const recognitionRef = useRef(null);
  const restartTimerRef = useRef(null);
  const backoffRef = useRef(300);
  const stoppedRef = useRef(false);

  useEffect(() => {
    enabledRef.current = enabled;
    phraseRef.current = wakePhrase;
    onWakeRef.current = onWake;
    onCommandRef.current = onCommand;
    onErrorRef.current = onError;
  }, [enabled, wakePhrase, onWake, onCommand, onError]);

  const enterAwake = useCallback(() => {
    awakeUntilRef.current = performance.now() + COMMAND_WINDOW_MS;
    setState("awake");
    clearTimeout(awakeTimerRef.current);
    awakeTimerRef.current = setTimeout(() => {
      if (enabledRef.current && !stoppedRef.current) setState("listening");
    }, COMMAND_WINDOW_MS);
  }, []);

  const exitAwake = useCallback(() => {
    awakeUntilRef.current = 0;
    clearTimeout(awakeTimerRef.current);
    if (enabledRef.current && !stoppedRef.current) setState("listening");
  }, []);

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
      const t = setTimeout(() => setState("off"), 0);
      return () => clearTimeout(t);
    }

    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) {
      const t = setTimeout(() => setState("unsupported"), 0);
      return () => clearTimeout(t);
    }

    stoppedRef.current = false;
    const recognition = new Recognition();
    recognition.lang = "en-US";
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 3;
    recognitionRef.current = recognition;

    const scheduleRestart = () => {
      if (stoppedRef.current || !enabledRef.current) return;
      clearTimeout(restartTimerRef.current);
      const delay = backoffRef.current;
      backoffRef.current = Math.min(4000, backoffRef.current * 1.5);
      restartTimerRef.current = setTimeout(() => {
        if (stoppedRef.current || !enabledRef.current) return;
        try {
          recognition.start();
        } catch {
          // already starting
        }
      }, delay);
    };

    recognition.onstart = () => {
      backoffRef.current = 300;
      if (performance.now() < awakeUntilRef.current) setState("awake");
      else setState("listening");
    };

    recognition.onresult = (event) => {
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i];
        const alternatives = [...result].map((alt) => (alt.transcript || "").trim()).filter(Boolean);
        const top = alternatives[0] || "";
        if (!top) continue;

        const echo = getSpeechEchoInfo();
        const inEchoWindow = echo.speaking || performance.now() - echo.endedAt < ECHO_COOLDOWN_MS;
        const lowerTop = top.toLowerCase();

        // Always allow direct barge-in "stop" / "quiet" even while TTS is speaking
        if (inEchoWindow) {
          const isExplicitStop = /\b(stop|quiet|silence)\b/.test(lowerTop) && top.split(/\s+/).length <= 3;
          if (!isExplicitStop && (isEchoOfSpeech(top, echo.lastText) || echo.speaking)) {
            continue;
          }
          if (isExplicitStop) {
            onCommandRef.current?.("stop");
            return;
          }
        }

        // Fast interim wake detection lets us chime instantly before user finishes speaking
        if (!result.isFinal) {
          const peek = matchWakeWord(top, phraseRef.current);
          if (peek.woke && !peek.command && performance.now() >= awakeUntilRef.current) {
            setLastHeard(top);
            enterAwake();
            onWakeRef.current?.();
          }
          continue;
        }

        setLastHeard(top);
        const match = alternatives
          .map((alt) => matchWakeWord(alt, phraseRef.current))
          .find((m) => m.woke);

        if (match) {
          if (match.command) {
            exitAwake();
            onCommandRef.current?.(match.command);
          } else {
            enterAwake();
            onWakeRef.current?.();
          }
        } else if (performance.now() < awakeUntilRef.current) {
          exitAwake();
          onCommandRef.current?.(top);
        }
      }
    };

    recognition.onerror = (event) => {
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        stoppedRef.current = true;
        setState("error");
        onErrorRef.current?.("Microphone access is blocked. Allow microphone permission to use the wake word.");
        return;
      }
      if (event.error !== "no-speech" && event.error !== "aborted") {
        setState("listening");
      }
    };

    recognition.onend = () => {
      if (!stoppedRef.current && enabledRef.current) scheduleRestart();
    };

    try {
      recognition.start();
    } catch {
      scheduleRestart();
    }

    return () => {
      stoppedRef.current = true;
      clearTimeout(restartTimerRef.current);
      clearTimeout(awakeTimerRef.current);
      try {
        recognition.abort();
      } catch {
        // ignore
      }
    };
  }, [enabled, enterAwake, exitAwake]);

  return { state, lastHeard, triggerAwake: enterAwake };
}
