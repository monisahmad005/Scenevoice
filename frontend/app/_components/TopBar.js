"use client";

/**
 * Application header bar: skip-to-controls link for keyboard/screen-reader users, `LogoMark`,
 * wake-word pill with live mic-level meter, backend readiness summary, optional sleep/power
 * button (returns to `WakeScreen`), Help (`?`), and Settings actions.
 */

import { CircleHelp, Ear, MicOff, Power, Settings2 } from "lucide-react";
import { Dot, IconButton, cx } from "./ui";

export function LogoMark({ className = "h-10 w-10" }) {
  return (
    <svg viewBox="0 0 40 40" aria-hidden="true" className={className}>
      <rect width="40" height="40" rx="12" fill="var(--accent)" />
      <path
        d="M7 20c3.4-5.6 8-8.4 13-8.4S29.6 14.4 33 20c-3.4 5.6-8 8.4-13 8.4S10.4 25.6 7 20Z"
        fill="none"
        stroke="var(--accent-ink)"
        strokeWidth="2.6"
        strokeLinejoin="round"
      />
      <rect x="15.6" y="16.4" width="2.2" height="7.2" rx="1.1" fill="var(--accent-ink)" />
      <rect x="19" y="14.4" width="2.2" height="11.2" rx="1.1" fill="var(--accent-ink)" />
      <rect x="22.4" y="17.4" width="2.2" height="5.2" rx="1.1" fill="var(--accent-ink)" />
    </svg>
  );
}

// Summarizes backend model health; excludes optional offline `stt` and disabled models
// so an unused model never prevents the status pill from showing "Ready".
export function serviceSummary(health) {
  if (!health) return { tone: "idle", text: "Connecting", detail: "Checking the scene service" };
  if (!health.online) return { tone: "danger", text: "Service offline", detail: "Start the backend on port 8000" };
  if (health.mode === "mock") return { tone: "warn", text: "Demo data", detail: "Backend is in mock mode" };
  const activeModels = Object.entries(health.models || {})
    .filter(([key, m]) => key !== "stt" && m.state !== "disabled")
    .map(([, m]) => m);
  const ready = activeModels.filter((m) => m.state === "ready").length;
  const failed = activeModels.filter((m) => m.state === "error").length;
  if (failed) return { tone: "warn", text: `${ready}/${activeModels.length} ready`, detail: "Some models failed to load" };
  if (ready < activeModels.length) return { tone: "warn", text: `Warming up ${ready}/${activeModels.length}`, detail: "Models are loading", pulse: true };
  return { tone: "ok", text: "Ready", detail: "All vision models loaded" };
}

export default function TopBar({ health, wakeState, micLevel = 0, onToggleWake, onSleep, onHelp, onSettings }) {
  const summary = serviceSummary(health);
  const isAwake = wakeState === "awake";
  const isListening = wakeState === "listening";
  const isError = wakeState === "error";

  return (
    <header className="mx-auto flex w-full max-w-[1440px] items-center gap-3 px-4 pt-4 sm:px-6 sm:pt-6">
      <a href="#main" className="sr-only-focusable rounded-xl bg-accent px-4 py-2 font-bold text-accent-ink">
        Skip to main controls
      </a>
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <LogoMark />
        <div className="min-w-0">
          <h1 className="text-xl font-bold leading-none tracking-tight text-fg sm:text-[1.375rem]">SceneVoice</h1>
          <p className="mt-1 hidden truncate text-sm text-fg-3 sm:block">Activity tracking · Wake word · Natural voice · 3D audio</p>
        </div>
      </div>

      {wakeState !== "unsupported" && (
        <button
          type="button"
          onClick={onToggleWake}
          title="Click to toggle always-on 'Hi Scene Voice' wake word"
          className={cx(
            "hidden items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-bold transition-colors sm:inline-flex",
            isAwake
              ? "border-amber bg-amber-soft text-amber"
              : isListening
                ? "border-accent bg-accent-soft text-accent"
                : isError
                  ? "border-danger bg-danger-soft text-danger"
                  : "border-line bg-surface text-fg-2 hover:border-line-strong"
          )}
        >
          {isError ? <MicOff aria-hidden="true" className="h-3.5 w-3.5" /> : <Ear aria-hidden="true" className="h-3.5 w-3.5" />}
          {isListening && (
            <span aria-hidden="true" className="flex h-3 items-center gap-[2px]">
              {[0.5, 1, 0.7].map((mult, idx) => (
                <span
                  key={idx}
                  className="w-[2.5px] rounded-full bg-accent transition-all duration-100"
                  style={{ height: `${Math.max(25, Math.min(100, micLevel * 100 * mult + 20))}%` }}
                />
              ))}
            </span>
          )}
          <span>
            {isAwake
              ? "Listening for command…"
              : isListening
                ? "Say “Hi Scene Voice”"
                : isError
                  ? "Mic blocked — click to retry"
                  : "Enable wake word"}
          </span>
        </button>
      )}

      <div
        className="hidden items-center gap-2.5 rounded-full border border-line bg-surface px-3.5 py-2 text-sm font-semibold text-fg-2 md:inline-flex"
        title={summary.detail}
      >
        <Dot tone={summary.tone} pulse={summary.pulse} />
        <span>{summary.text}</span>
      </div>

      {onSleep && <IconButton icon={Power} label="Return to microphone screen (say sleep)" onClick={onSleep} />}
      <IconButton icon={CircleHelp} label="Help and keyboard shortcuts (?)" onClick={onHelp} />
      <IconButton icon={Settings2} label="Settings" onClick={onSettings} />
    </header>
  );
}
