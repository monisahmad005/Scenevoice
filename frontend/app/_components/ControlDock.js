"use client";

import { useState } from "react";
import {
  Activity,
  AudioLines,
  Ear,
  Hand,
  ListCollapse,
  ListTree,
  Loader2,
  MessageSquare,
  Mic,
  MicOff,
  Pause,
  Play,
  Radar,
  Radio,
  RotateCcw,
  ScanEye,
  ScanText,
  Search,
  Send,
  Square,
  X,
} from "lucide-react";
import { Segmented, ToolButton, cx } from "./ui";

function DescribeButton({ busy, busyLabel, onDescribe, compact }) {
  return (
    <button
      type="button"
      onClick={onDescribe}
      aria-disabled={busy}
      aria-describedby="describe-hint"
      className={cx(
        "group relative flex w-full items-center gap-4 overflow-hidden rounded-[1.375rem] text-left font-bold transition-[background-color,transform] active:scale-[0.99]",
        compact ? "min-h-16 px-4" : "min-h-[5.25rem] px-5 sm:px-6",
        busy ? "cursor-progress bg-surface-3 text-fg" : "bg-accent text-accent-ink hover:bg-accent-hover"
      )}
    >
      <span
        className={cx(
          "grid shrink-0 place-items-center rounded-2xl",
          compact ? "h-11 w-11" : "h-14 w-14",
          busy ? "bg-surface-2 text-accent" : "pulse-ring bg-accent-ink/10"
        )}
      >
        {busy ? (
          <Loader2 aria-hidden="true" className="h-7 w-7 motion-safe:animate-spin" strokeWidth={2.4} />
        ) : (
          <ScanEye aria-hidden="true" className="h-7 w-7" strokeWidth={2.4} />
        )}
      </span>
      <span className="min-w-0 flex-1">
        <span className={cx("block leading-tight", compact ? "text-lg" : "text-[1.375rem] sm:text-2xl")}>
          {busy ? busyLabel || "Analysing scene" : "Describe scene"}
        </span>
        {!compact && (
          <span id="describe-hint" className={cx("mt-0.5 block text-sm font-semibold", busy ? "text-fg-3" : "opacity-75")}>
            {busy ? "Streaming results as each stage finishes" : "Instant objects, depth, text & grounded summary"}
          </span>
        )}
      </span>
      {!compact && (
        <span aria-hidden="true" className={cx("kbd hidden sm:inline-flex", !busy && "border-accent-ink/30 bg-accent-ink/10 text-accent-ink")}>
          Space
        </span>
      )}
    </button>
  );
}

export default function ControlDock(props) {
  const {
    busy,
    busyLabel,
    onDescribe,
    onReadText,
    onReplay,
    onTogglePause,
    speaking,
    paused,
    onStop,
    live,
    onToggleLive,
    liveAvailable,
    listening,
    onVoice,
    voiceSupported,
    wakeState,
    wakeEnabled,
    onToggleWake,
    wakeInterim,
    wakeLastHeard,
    micLevel = 0,
    activityEnabled,
    onToggleActivity,
    gesturesEnabled,
    onToggleGestures,
    onSweep,
    findTarget,
    onClearFind,
    onAsk,
    verbosity,
    onVerbosity,
  } = props;

  const [question, setQuestion] = useState("");
  const submitQuestion = (event) => {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) return;
    onAsk?.(trimmed);
    setQuestion("");
  };

  const wakeLabel = wakeState === "awake" ? "Awake…" : wakeEnabled ? "Wake: on" : "Wake word";
  const showVoiceStrip = wakeState === "listening" || wakeState === "awake" || wakeState === "error" || listening || wakeLastHeard;

  return (
    <>
      <section id="main" aria-label="Controls" className="card flex scroll-mt-4 flex-col gap-3 p-3 sm:p-4">
        <DescribeButton busy={busy} busyLabel={busyLabel} onDescribe={onDescribe} />

        {/* Real-time Wake Word / Mic Transcript Diagnostic Bar */}
        {showVoiceStrip && (
          <div
            className={cx(
              "flex items-center gap-3 rounded-2xl border px-3.5 py-2 text-sm font-semibold",
              wakeState === "awake" || listening
                ? "border-amber bg-amber-soft text-fg"
                : wakeState === "error"
                  ? "border-danger bg-danger-soft text-fg"
                  : "border-line bg-surface-2 text-fg-2"
            )}
          >
            {wakeState === "error" ? (
              <MicOff aria-hidden="true" className="h-4 w-4 shrink-0 text-danger" />
            ) : (
              <span aria-hidden="true" className="flex h-4 w-4 shrink-0 items-center justify-center gap-[2px]">
                {[0.5, 1, 0.7].map((mult, idx) => (
                  <span
                    key={idx}
                    className={cx("w-[3px] rounded-full transition-all duration-100", wakeState === "awake" || listening ? "bg-amber" : "bg-accent")}
                    style={{ height: `${Math.max(25, Math.min(100, micLevel * 100 * mult + 22))}%` }}
                  />
                ))}
              </span>
            )}
            <span className="min-w-0 flex-1 truncate">
              {wakeState === "awake"
                ? wakeInterim
                  ? `Hearing: “${wakeInterim}”`
                  : "Awake! Speak your command now…"
                : listening
                  ? "Listening for one command…"
                  : wakeState === "error"
                    ? "Mic blocked — click Wake word to retry after allowing permission."
                    : wakeInterim
                      ? `Hearing: “${wakeInterim}”`
                      : wakeLastHeard
                        ? `Last heard: “${wakeLastHeard}”`
                        : "Mic ready — say “Hey SceneVoice” followed by a command."}
            </span>
          </div>
        )}

        {findTarget && (
          <div className="flex items-center gap-3 rounded-2xl border border-amber bg-amber-soft px-4 py-2.5 text-sm font-bold text-fg">
            <Search aria-hidden="true" className="h-4 w-4 shrink-0 text-amber" />
            <span className="min-w-0 flex-1">Finding “{findTarget}” with 3D spatial sonar…</span>
            <button
              type="button"
              onClick={onClearFind}
              className="inline-flex min-h-9 items-center gap-1 rounded-xl border border-line bg-surface px-3 text-xs font-bold text-fg"
            >
              <X aria-hidden="true" className="h-3.5 w-3.5" /> Stop
            </button>
          </div>
        )}

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          <ToolButton icon={ScanText} label="Read text" shortcut="R" onClick={onReadText} />
          <ToolButton icon={RotateCcw} label="Repeat" shortcut="A" onClick={onReplay} />
          <ToolButton
            icon={paused ? Play : Pause}
            label={paused ? "Resume" : "Pause"}
            shortcut="P"
            onClick={onTogglePause}
            disabled={!speaking}
          />
          <ToolButton icon={Square} label="Stop voice" shortcut="S" onClick={onStop} tone="danger" />
          <ToolButton
            icon={Radio}
            label={live ? "Live: on" : "Live mode"}
            shortcut="L"
            onClick={onToggleLive}
            active={live}
            aria-pressed={live}
            disabled={!liveAvailable && !live}
            title={liveAvailable ? "Track objects & approaching hazards" : "Live mode needs the camera"}
          />
          <ToolButton
            icon={Activity}
            label={activityEnabled ? "Activity: on" : "Activity"}
            shortcut="T"
            onClick={onToggleActivity}
            active={activityEnabled}
            aria-pressed={activityEnabled}
            disabled={!liveAvailable && !activityEnabled}
            title="Real-time person pose & motion tracking"
          />
          {voiceSupported ? (
            <ToolButton
              icon={listening || wakeState === "awake" ? MicOff : Mic}
              label={listening || wakeState === "awake" ? "Listening" : "Voice cmd"}
              shortcut="V"
              onClick={onVoice}
              active={listening || wakeState === "awake"}
              aria-pressed={listening || wakeState === "awake"}
            />
          ) : (
            <ToolButton icon={MicOff} label="Voice unavailable" disabled title="Speech recognition needs Chrome or Edge" />
          )}
          <ToolButton
            icon={Ear}
            label={wakeLabel}
            shortcut="W"
            onClick={onToggleWake}
            active={wakeEnabled}
            aria-pressed={wakeEnabled}
            disabled={!voiceSupported && !wakeEnabled}
            title="Hands-free 'Hey SceneVoice' wake word"
          />
          <ToolButton
            icon={Hand}
            label={gesturesEnabled ? "Gestures: on" : "Gestures"}
            shortcut="G"
            onClick={onToggleGestures}
            active={gesturesEnabled}
            aria-pressed={gesturesEnabled}
            disabled={!liveAvailable && !gesturesEnabled}
            title="MediaPipe webcam hand gestures"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <ToolButton icon={Radar} label="3D Audio sweep" shortcut="E" onClick={onSweep} className="flex-1" />
        </div>

        <form onSubmit={submitQuestion} className="flex items-center gap-2 rounded-2xl border border-line bg-surface-2 p-1.5 pl-3">
          <MessageSquare aria-hidden="true" className="h-4 w-4 shrink-0 text-iris" />
          <label htmlFor="vqa-input" className="sr-only">
            Ask a question about the scene
          </label>
          <input
            id="vqa-input"
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask anything (e.g. What is that person doing?)"
            className="min-h-10 min-w-0 flex-1 bg-transparent text-sm font-semibold text-fg placeholder:text-fg-3 focus:outline-none"
          />
          <button
            type="submit"
            disabled={busy || !question.trim()}
            aria-label="Send question"
            className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-iris px-3.5 text-sm font-bold text-[#0b1324] transition-opacity disabled:opacity-40"
          >
            <Send aria-hidden="true" className="h-4 w-4" /> Ask
          </button>
        </form>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-2xl bg-surface-2 px-3 py-2">
          <span id="verbosity-label" className="flex items-center gap-2 text-sm font-semibold text-fg-2">
            <AudioLines aria-hidden="true" className="h-4 w-4" />
            Detail level <span className="kbd">O</span>
          </span>
          <Segmented
            label="Detail level"
            value={verbosity}
            onChange={onVerbosity}
            size="sm"
            className="ml-auto min-w-[15rem] flex-1 sm:flex-none"
            options={[
              { value: "short", label: "Brief", icon: ListCollapse },
              { value: "detailed", label: "Detailed", icon: ListTree },
            ]}
          />
        </div>
      </section>

      <nav
        aria-label="Quick actions"
        className="fixed inset-x-0 bottom-0 z-30 border-t border-line bg-bg/90 px-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] pt-3 backdrop-blur-lg lg:hidden"
      >
        <div className="mx-auto flex max-w-xl items-center gap-2">
          <div className="flex-1">
            <DescribeButton busy={busy} busyLabel={busyLabel} onDescribe={onDescribe} compact />
          </div>
          <button
            type="button"
            onClick={onReadText}
            aria-label="Read text"
            className="grid h-16 w-16 place-items-center rounded-[1.375rem] border border-line bg-surface-2 text-fg"
          >
            <ScanText aria-hidden="true" className="h-6 w-6" />
          </button>
          <button
            type="button"
            onClick={onStop}
            aria-label="Stop voice"
            className="grid h-16 w-16 place-items-center rounded-[1.375rem] bg-danger text-danger-ink"
          >
            <Square aria-hidden="true" className="h-6 w-6" fill="currentColor" />
          </button>
        </div>
      </nav>
    </>
  );
}
