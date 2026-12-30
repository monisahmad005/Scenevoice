"use client";

/**
 * On-device backend pipeline diagnostics card: lists model readiness, hardware/memory info,
 * per-stage latency breakdown bar (`Detect`, `Depth`, `Read`, `Describe`), cache/OCR-gating
 * flags, session KPIs, and an evaluation CSV export link.
 */

import { Cpu, Download, Eye, Layers, Mic, ScanText, Sparkles, Zap } from "lucide-react";
import { STATS_EXPORT_URL } from "../_lib/api";
import { Dot, SectionTitle, cx } from "./ui";

// Stage bar segments aligned with the app's color legend (sky=detect, mint=depth, amber=OCR, iris=VLM).
const STAGES = [
  { key: "objects", label: "Detect", color: "bg-[#56B4E9]" },
  { key: "depth", label: "Depth", color: "bg-accent" },
  { key: "text", label: "Read", color: "bg-amber" },
  { key: "describe", label: "Describe", color: "bg-iris" },
];

const MODEL_META = {
  detector: { icon: Eye, role: "Object detection" },
  depth: { icon: Layers, role: "Depth / proximity" },
  ocr: { icon: ScanText, role: "Text recognition" },
  vlm: { icon: Sparkles, role: "Scene description & Q&A" },
  stt: { icon: Mic, role: "Offline STT (optional)" },
};

// Maps backend model lifecycle states to status dot tones and labels (`Lazy` = loads on first use).
function stateInfo(model) {
  switch (model?.state) {
    case "ready":
      return { tone: "ok", text: model.load_ms ? `Ready · ${(model.load_ms / 1000).toFixed(1)} s` : "Ready" };
    case "loading":
      return { tone: "warn", text: "Loading…", pulse: true };
    case "error":
      return { tone: "danger", text: "Failed to load" };
    case "disabled":
      return { tone: "idle", text: "Off" };
    default:
      return { tone: "idle", text: "Lazy" };
  }
}

export default function PipelineCard({ health, result, session }) {
  const models = health?.online ? health.models || {} : {};
  const timings = result?.timings;
  const total = timings ? STAGES.reduce((sum, s) => sum + (timings[s.key] || 0), 0) : 0;
  const cache = health?.cache;

  return (
    <section aria-labelledby="pipeline-title" className="card flex flex-col gap-4 p-5 sm:p-6">
      <SectionTitle
        icon={Cpu}
        id="pipeline-title"
        aside={
          health?.online && (
            <span className="text-xs font-semibold text-fg-3">
              {health.device?.toUpperCase()}
              {health.memory_mb ? ` · ${(health.memory_mb / 1024).toFixed(1)} GB` : ""}
            </span>
          )
        }
      >
        On-device pipeline
      </SectionTitle>

      {!health?.online ? (
        <p className="rounded-2xl bg-danger-soft px-4 py-3 text-sm font-semibold text-fg">
          {health ? "The backend is not reachable. Start it with: uvicorn main:app --port 8000" : "Checking the backend…"}
        </p>
      ) : (
        <ul className="flex flex-col gap-2">
          {["detector", "depth", "ocr", "vlm"].map((key) => {
            const model = models[key];
            const meta = MODEL_META[key];
            const Icon = meta.icon;
            const info = stateInfo(model);
            return (
              <li key={key} className="flex items-center gap-3 rounded-2xl bg-surface-2 px-3 py-2.5">
                <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-surface-3 text-fg-2">
                  <Icon aria-hidden="true" className="h-4 w-4" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-bold text-fg">{model?.label || meta.role}</span>
                  <span className="block truncate text-xs font-semibold text-fg-3" title={model?.error || model?.model}>
                    {meta.role} · {model?.error ? model.error : model?.model}
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-2 text-xs font-semibold text-fg-2">
                  <Dot tone={info.tone} pulse={info.pulse} />
                  <span className="hidden sm:inline">{info.text}</span>
                </span>
              </li>
            );
          })}
        </ul>
      )}

      {timings && total > 0 && (
        <div className="flex flex-col gap-2">
          <div className="flex items-baseline justify-between gap-2 text-sm">
            <span className="flex items-center gap-1.5 font-semibold text-fg-2">
              Last scan
              {result?.cacheHit && (
                <span className="inline-flex items-center gap-1 rounded-full bg-ok-soft px-2 py-0.5 text-xs font-bold text-ok">
                  <Zap aria-hidden="true" className="h-3 w-3" /> Cached
                </span>
              )}
              {result?.ocrSkipped && (
                <span className="rounded-full bg-accent-soft px-2 py-0.5 text-xs font-bold text-accent">OCR gated</span>
              )}
            </span>
            <span className="font-mono font-semibold text-fg">{timings.total} ms</span>
          </div>
          <div
            className="flex h-3 w-full gap-0.5 overflow-hidden rounded-full bg-surface-3"
            role="img"
            aria-label={STAGES.map((s) => `${s.label} ${timings[s.key] || 0} milliseconds`).join(", ")}
          >
            {STAGES.map((stage) =>
              timings[stage.key] ? (
                <span key={stage.key} className={cx("h-full", stage.color)} style={{ width: `${(timings[stage.key] / total) * 100}%` }} />
              ) : null
            )}
          </div>
          <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs font-semibold text-fg-3">
            {STAGES.map((stage) => (
              <li key={stage.key} className="flex items-center gap-1.5">
                <span aria-hidden="true" className={cx("h-2 w-2 rounded-full", stage.color)} />
                {stage.label} <span className="font-mono text-fg-2">{timings[stage.key] ?? "–"} ms</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      <dl className="grid grid-cols-3 gap-2 text-center">
        {[
          { label: "Scans", value: session.scans },
          { label: "Avg time", value: session.scans ? `${(session.avgMs / 1000).toFixed(1)} s` : "–" },
          { label: "Cache hit", value: cache && (cache.hits + cache.misses > 0) ? `${cache.hit_rate_pct}%` : session.rated ? `${Math.round((session.helpful / session.rated) * 100)}%` : "–" },
        ].map((stat) => (
          <div key={stat.label} className="rounded-2xl bg-surface-2 px-2 py-3">
            <dt className="text-xs font-bold uppercase tracking-wider text-fg-3">{stat.label}</dt>
            <dd className="mt-1 font-mono text-lg font-bold text-fg">{stat.value}</dd>
          </div>
        ))}
      </dl>

      {health?.online && (
        <a
          href={STATS_EXPORT_URL}
          download="scenevoice-evaluation.csv"
          className="inline-flex min-h-10 items-center justify-center gap-2 rounded-2xl border border-line bg-surface-2 px-4 text-sm font-semibold text-fg-2 transition-colors hover:border-line-strong hover:text-fg"
        >
          <Download aria-hidden="true" className="h-4 w-4" /> Export evaluation CSV
        </a>
      )}
    </section>
  );
}
