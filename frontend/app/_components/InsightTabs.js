"use client";

/**
 * Four-tab scene inspection panel (`Objects`, `Activity`, `Text`, `History`) implementing the
 * WAI-ARIA `tablist` pattern with roving `tabIndex` and Left/Right arrow navigation.
 * Every list entry can be activated to speak aloud; object rows also highlight their box on the HUD.
 */

import { useRef, useState } from "react";
import { Activity, Boxes, History, ScanText, Volume2 } from "lucide-react";
import { BOX_COLORS, confidenceWord, position, withCount } from "../_lib/narration";
import { cx } from "./ui";

function Empty({ children }) {
  return <p className="rounded-2xl border border-dashed border-line px-4 py-6 text-center text-fg-3">{children}</p>;
}

// Lists detected objects with clock position, distance, activity tag, and confidence bar.
// Hover/focus syncs `highlight` back to `CgHudCanvas`; click speaks + plays spatial ping.
function ObjectsPanel({ result, onHighlight, onSpeak }) {
  if (!result) return <Empty>Objects the camera finds will be listed here.</Empty>;
  if (!result.objects.length) return <Empty>No objects were detected in this scene.</Empty>;
  return (
    <ul className="flex flex-col gap-2" onMouseLeave={() => onHighlight(null)}>
      {result.objects.map((object, index) => {
        const where = position(object.box, result.frame, object.position);
        const color = object.approaching ? "#ff5c72" : BOX_COLORS[index % BOX_COLORS.length];
        const pct = Math.round((object.confidence || 0) * 100);
        const act = object.activity && object.activity !== "stationary" ? ` · ${object.activity.replace(/_/g, " ")}` : "";
        const spoken = `${withCount(object.label, 1)} at ${where.clock}, ${where.phrase}${act}. ${confidenceWord(object.confidence)} confidence.`;
        return (
          <li key={`${object.track_id ?? object.label}-${index}`}>
            <button
              type="button"
              onMouseEnter={() => onHighlight(index)}
              onFocus={() => onHighlight(index)}
              onBlur={() => onHighlight(null)}
              onClick={() => onSpeak(spoken, object)}
              aria-label={`${spoken} Press to hear it.`}
              className="group flex w-full items-center gap-3 rounded-2xl border border-line bg-surface-2 px-3 py-2.5 text-left transition-colors hover:border-line-strong hover:bg-surface-3"
            >
              <span aria-hidden="true" className="h-9 w-1.5 shrink-0 rounded-full" style={{ background: color }} />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-2 font-bold capitalize text-fg">
                  {object.label}
                  {object.approaching && (
                    <span className="rounded-full bg-danger-soft px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-danger">
                      Approaching
                    </span>
                  )}
                </span>
                <span className="block text-sm text-fg-3 first-letter:uppercase">
                  {where.clock} · {where.phrase}
                  {act}
                </span>
              </span>
              <span className="flex w-20 shrink-0 flex-col items-end gap-1">
                <span className="font-mono text-sm font-semibold text-fg-2">{pct}%</span>
                <span aria-hidden="true" className="h-1.5 w-full overflow-hidden rounded-full bg-surface-3">
                  <span className="block h-full rounded-full" style={{ width: `${pct}%`, background: color }} />
                </span>
              </span>
              <Volume2 aria-hidden="true" className="h-4 w-4 shrink-0 text-fg-3 opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100" />
            </button>
          </li>
        );
      })}
    </ul>
  );
}

// Chronological feed of pose, motion, expression, head-pose, and live-tracker events.
function ActivityPanel({ activityLog = [], onSpeak }) {
  if (!activityLog.length) return <Empty>Movement and human activity events (walking, waving, sitting, bending, approaching) appear here in real time.</Empty>;
  return (
    <ul className="flex flex-col gap-2">
      {activityLog.map((entry) => (
        <li key={entry.id}>
          <button
            type="button"
            onClick={() => onSpeak(entry.spoken || entry.label)}
            className={cx(
              "flex w-full items-center gap-3 rounded-2xl border px-3 py-2.5 text-left transition-colors",
              entry.urgent ? "border-danger bg-danger-soft" : "border-line bg-surface-2 hover:border-line-strong"
            )}
          >
            <Activity aria-hidden="true" className={cx("h-4 w-4 shrink-0", entry.urgent ? "text-danger" : "text-iris")} />
            <span className="min-w-0 flex-1">
              <span className="block text-sm font-bold text-fg">{entry.spoken || entry.label}</span>
              <span className="block text-xs font-semibold text-fg-3">
                {entry.at} · {entry.source || "pose"}
              </span>
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

// Clickable OCR text lines; each row speaks the recognized string verbatim.
function TextPanel({ result, onSpeak }) {
  if (!result) return <Empty>Printed text found in the scene will appear here.</Empty>;
  if (!result.text.length) return <Empty>No readable text in this scene. Move closer and add light.</Empty>;
  return (
    <ul className="flex flex-col gap-2">
      {result.text.map((item, index) => (
        <li key={`t-${index}`}>
          <button
            type="button"
            onClick={() => onSpeak(item.value)}
            aria-label={`Text: ${item.value}. Press to hear it.`}
            className="group flex w-full items-center gap-3 rounded-2xl border border-line bg-surface-2 px-4 py-3 text-left transition-colors hover:border-amber hover:bg-amber-soft"
          >
            <span className="min-w-0 flex-1 break-words font-mono text-lg font-semibold text-amber">{item.value}</span>
            {item.confidence != null && <span className="font-mono text-sm text-fg-3">{Math.round(item.confidence * 100)}%</span>}
            <Volume2 aria-hidden="true" className="h-4 w-4 shrink-0 text-fg-3" />
          </button>
        </li>
      ))}
    </ul>
  );
}

// Session-scoped scan history allowing users to restore a previous captured frame and narration.
function HistoryPanel({ history, currentId, onRestore }) {
  if (!history.length) return <Empty>Your recent scans will be kept here for this session.</Empty>;
  return (
    <ul className="flex flex-col gap-2">
      {history.map((item) => (
        <li key={item.id}>
          <button
            type="button"
            onClick={() => onRestore(item)}
            aria-current={item.id === currentId ? "true" : undefined}
            className={cx(
              "flex w-full items-center gap-3 rounded-2xl border p-2 pr-3 text-left transition-colors",
              item.id === currentId ? "border-accent bg-accent-soft" : "border-line bg-surface-2 hover:border-line-strong hover:bg-surface-3"
            )}
          >
            {item.thumb ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={item.thumb} alt="" className="h-14 w-20 shrink-0 rounded-xl bg-black object-cover" />
            ) : (
              <span className="h-14 w-20 shrink-0 rounded-xl bg-surface-3" />
            )}
            <span className="min-w-0 flex-1">
              <span className="line-clamp-2 text-sm font-semibold text-fg">{item.narration}</span>
              <span className="mt-0.5 block text-xs font-semibold text-fg-3">
                {item.at} · {item.objects.length} objects · {item.text.length} text
              </span>
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

export default function InsightTabs({ result, history, activityLog, onHighlight, onSpeak, onRestore }) {
  const [tab, setTab] = useState("objects");
  const refs = useRef({});
  const tabs = [
    { id: "objects", label: "Objects", icon: Boxes, count: result?.objects.length },
    { id: "activity", label: "Activity", icon: Activity, count: activityLog?.length || undefined },
    { id: "text", label: "Text", icon: ScanText, count: result?.text.length },
    { id: "history", label: "History", icon: History, count: history.length || undefined },
  ];

  // Roving tabIndex navigation across tabs with wrap-around; stops propagation so arrow keys
  // inside the tablist never trigger global shortcuts in SceneApp.
  const onKeyDown = (event, index) => {
    const delta = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    if (!delta) return;
    event.preventDefault();
    event.stopPropagation();
    const next = tabs[(index + delta + tabs.length) % tabs.length].id;
    setTab(next);
    refs.current[next]?.focus();
  };

  return (
    <section aria-label="Scene details" className="card flex flex-col gap-4 p-3 sm:p-4">
      <div role="tablist" aria-label="Scene details" className="flex gap-1 overflow-x-auto rounded-2xl bg-surface-2 p-1">
        {tabs.map((item, index) => {
          const selected = tab === item.id;
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              ref={(node) => (refs.current[item.id] = node)}
              id={`tab-${item.id}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls={`panel-${item.id}`}
              tabIndex={selected ? 0 : -1}
              onClick={() => setTab(item.id)}
              onKeyDown={(event) => onKeyDown(event, index)}
              className={cx(
                "inline-flex min-h-11 shrink-0 flex-1 items-center justify-center gap-1.5 rounded-xl px-2 text-xs font-bold transition-colors sm:text-sm",
                selected ? "bg-surface text-fg shadow-sm ring-1 ring-line" : "text-fg-3 hover:text-fg"
              )}
            >
              <Icon aria-hidden="true" className="h-4 w-4" strokeWidth={2.4} />
              {item.label}
              {item.count != null && (
                <span className={cx("rounded-full px-1.5 font-mono text-xs", selected ? "bg-accent text-accent-ink" : "bg-surface-3 text-fg-2")}>
                  {item.count}
                </span>
              )}
            </button>
          );
        })}
      </div>
      <div id={`panel-${tab}`} role="tabpanel" aria-labelledby={`tab-${tab}`} className="max-h-[26rem] overflow-y-auto pr-1">
        {tab === "objects" && <ObjectsPanel result={result} onHighlight={onHighlight} onSpeak={onSpeak} />}
        {tab === "activity" && <ActivityPanel activityLog={activityLog} onSpeak={onSpeak} />}
        {tab === "text" && <TextPanel result={result} onSpeak={onSpeak} />}
        {tab === "history" && <HistoryPanel history={history} currentId={result?.id} onRestore={onRestore} />}
      </div>
    </section>
  );
}
