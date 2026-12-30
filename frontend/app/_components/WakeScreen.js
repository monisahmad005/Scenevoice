"use client";

import { useCallback, useEffect, useState } from "react";
import { cue } from "../_lib/feedback";
import { pickBestIntent } from "../_lib/intents";
import { getSettings, useSettings } from "../_lib/settings";
import { useWakeWord } from "../_lib/wakeWord";
import { Mic, MicOff } from "lucide-react";

/**
 * Minimalist, full-viewport launch gate showing only a microphone.
 * Starts the full SceneVoice app as soon as the user says "Hi Scene Voice"
 * (or taps the microphone / presses Space or Enter as an accessible fallback).
 */
export default function WakeScreen({ onActivate }) {
  const settings = useSettings();
  const [retryKey, setRetryKey] = useState(0);
  const [activated, setActivated] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const activate = useCallback(
    (commandAlternatives = null) => {
      if (activated) return;
      setActivated(true);
      cue("wake", getSettings());
      onActivate?.(commandAlternatives);
    },
    [activated, onActivate]
  );

  const wake = useWakeWord({
    enabled: !activated,
    wakePhrase: settings.wakePhrase || "hi scene voice",
    lang: settings.speechLang || "en-GB",
    retryKey,
    onWake: () => activate(null),
    onCommand: (alternatives) => {
      // Ignore sleep/shutdown while already asleep on the wake gate; forward all other commands.
      const action = pickBestIntent(alternatives).action;
      if (action === "shutdown" || action === "sleep") return;
      activate(alternatives);
    },
    onError: (msg) => setErrorMsg(msg),
  });

  const handleMicClick = () => {
    if (wake.state === "error" || wake.state === "off") {
      setErrorMsg("");
      setRetryKey((n) => n + 1);
      return;
    }
    activate(null);
  };

  // Accessible Space/Enter fallback to start or retry mic listening; skips focused buttons
  // so native button activation doesn't fire twice.
  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key === " " || event.key === "Enter") {
        if (event.target?.tagName === "BUTTON") return;
        event.preventDefault();
        if (wake.state === "error" || wake.state === "off") {
          setErrorMsg("");
          setRetryKey((n) => n + 1);
        } else {
          activate(null);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activate, wake.state]);

  const isListening = wake.state === "listening" || wake.state === "awake";
  const isError = wake.state === "error";
  const isUnsupported = wake.state === "unsupported";
  // Concentric rings breathe with live `micLevel` to confirm the microphone is actively receiving audio.
  const ringScale = isListening ? 1 + Math.min(0.45, wake.micLevel * 0.55) : 1;
  const outerRingScale = isListening ? 1.12 + Math.min(0.65, wake.micLevel * 0.85) : 1;

  const statusText = isError
    ? "Tap the microphone to allow listening"
    : isUnsupported
      ? "Tap the microphone to start"
      : activated
        ? "Starting…"
        : wake.meterDisabled
          ? "Listening (speech-only) — say “Hi Scene Voice”"
          : "Say “Hi Scene Voice”";

  const heardText = wake.interim || wake.lastHeard;

  const ariaLabel = isError
    ? "Microphone blocked. Tap to allow microphone access, then say Hi Scene Voice."
    : isUnsupported
      ? "Tap to start SceneVoice."
      : "Microphone listening. Say Hi Scene Voice to start, or tap to start now.";

  return (
    <main className="relative flex min-h-dvh w-full flex-col items-center justify-center overflow-hidden bg-bg px-6">
      <div className="relative flex flex-col items-center justify-center gap-8">
        <div className="relative grid place-items-center">
          <span
            aria-hidden="true"
            className="pointer-events-none absolute h-44 w-44 rounded-full bg-accent/15 transition-transform duration-150 sm:h-52 sm:w-52"
            style={{
              transform: `scale(${outerRingScale})`,
              opacity: isListening ? 0.5 + wake.micLevel * 0.5 : 0.2,
            }}
          />
          <span
            aria-hidden="true"
            className={`pointer-events-none absolute h-44 w-44 rounded-full border-2 transition-transform duration-100 sm:h-52 sm:w-52 ${
              isError ? "border-danger/60" : isListening ? "border-accent/60" : "border-line-strong"
            }`}
            style={{ transform: `scale(${ringScale})` }}
          />
          <button
            type="button"
            onClick={handleMicClick}
            aria-label={ariaLabel}
            className={`relative grid h-40 w-40 cursor-pointer place-items-center rounded-full border-2 shadow-2xl transition-all duration-200 focus-visible:outline-4 focus-visible:outline-offset-4 active:scale-95 sm:h-48 sm:w-48 ${
              isError
                ? "border-danger bg-danger-soft text-danger hover:bg-danger/20"
                : activated
                  ? "border-accent bg-accent text-accent-ink scale-105"
                  : isListening
                    ? "border-accent bg-surface text-accent hover:bg-accent-soft"
                    : "border-line-strong bg-surface text-fg-2 hover:border-accent hover:text-accent"
            }`}
          >
            {isError ? (
              <MicOff aria-hidden="true" className="h-16 w-16 sm:h-20 sm:w-20" strokeWidth={1.8} />
            ) : (
              <Mic aria-hidden="true" className="h-16 w-16 sm:h-20 sm:w-20" strokeWidth={1.8} />
            )}
          </button>
        </div>

        <p
          role="status"
          aria-live="polite"
          className={`text-center text-lg font-semibold tracking-wide sm:text-xl ${
            isError ? "text-danger" : "text-fg-2"
          }`}
        >
          {statusText}
        </p>

        {/* Minimal single-line feedback showing what SpeechRecognition actually heard or why it failed */}
        {!activated && (wake.sttError || heardText) && (
          <p className={`max-w-md truncate text-center text-sm font-medium ${wake.sttError ? "text-amber" : "text-fg-3"}`}>
            {wake.sttError || `Heard: “${heardText}”`}
          </p>
        )}

        {errorMsg && (
          <p className="sr-only" role="alert">
            {errorMsg}
          </p>
        )}
      </div>
    </main>
  );
}
