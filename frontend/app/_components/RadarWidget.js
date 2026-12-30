"use client";

import { Radar } from "lucide-react";
import { BOX_COLORS, HAZARDS, position } from "../_lib/narration";
import { SectionTitle } from "./ui";

const MAX_RANGE_M = 8.0;

/**
 * 2.5D Egocentric Spatial Radar minimap.
 * Projects detected objects onto polar rings (2m, 4m, 6m, 8m) relative to the user
 * standing at the bottom center looking upward.
 */
export default function RadarWidget({ result, findTarget = "" }) {
  const objects = result?.objects || [];
  const frame = result?.frame;
  const target = (findTarget || "").toLowerCase().trim();

  // Cap to 12 blips to keep the SVG readable; map normalized horizontal center `cx` in [0, 1]
  // to azimuth angle [-0.32π, +0.32π] (~±57.6°) and distance [0.6m, 8m] to radius [0..112px].
  // Polar-to-SVG centered on user origin (150, 136) pointing upward: x = cx0 + sin(θ)·r, y = cy0 - cos(θ)·r.
  const blips = objects.slice(0, 12).map((obj, idx) => {
    const where = position(obj.box, frame, obj.position);
    const [bx = 0, , bw = 0] = obj.box || [];
    const cx = obj.position?.cx ?? (frame?.w ? (bx + bw / 2) / frame.w : 0.5);
    // Horizontal azimuth -58 deg (left) to +58 deg (right)
    const angle = (cx * 2 - 1) * (Math.PI * 0.32);
    const clampedM = Math.max(0.6, Math.min(MAX_RANGE_M, where.distance_m));
    const r = (clampedM / MAX_RANGE_M) * 112;
    const x = 150 + Math.sin(angle) * r;
    const y = 136 - Math.cos(angle) * r;
    const isHazard = HAZARDS.has(obj.label);
    const isMatch = target && obj.label.toLowerCase().includes(target);
    return {
      id: obj.track_id ?? `${obj.label}-${idx}`,
      x,
      y,
      label: obj.label,
      distM: where.distance_m,
      approaching: Boolean(obj.approaching),
      isHazard,
      isMatch,
      color: obj.approaching ? "#ff5c72" : isMatch ? "#ffe600" : isHazard ? "#ff9f43" : BOX_COLORS[idx % BOX_COLORS.length],
    };
  });

  // Concise screen-reader alternative exposed via `role="img"` + `aria-label` on the SVG.
  const summary = blips.length
    ? `Spatial radar showing ${blips.length} objects: ${blips
        .slice(0, 4)
        .map((b) => `${b.label} at ${b.distM.toFixed(1)} meters`)
        .join(", ")}.`
    : "Spatial radar empty. No objects currently mapped.";

  return (
    <section aria-labelledby="radar-title" className="card flex flex-col gap-3 p-4 sm:p-5">
      <SectionTitle
        icon={Radar}
        id="radar-title"
        aside={<span className="font-mono text-xs font-semibold text-fg-3">0–8 m egocentric</span>}
      >
        Spatial radar
      </SectionTitle>
      <div className="relative overflow-hidden rounded-2xl border border-line bg-surface-2">
        <svg viewBox="0 0 300 152" role="img" aria-label={summary} className="block h-auto w-full">
          {/* Polar sector background */}
          <path d="M150 136 L44 26 A148 148 0 0 1 256 26 Z" fill="var(--accent-soft)" opacity="0.55" />
          {/* Distance rings: 2m, 4m, 6m, 8m */}
          {[28, 56, 84, 112].map((radius, idx) => (
            <g key={radius}>
              <path
                d={`M ${150 - radius * Math.sin(Math.PI * 0.32)} ${136 - radius * Math.cos(Math.PI * 0.32)} A ${radius} ${radius} 0 0 1 ${150 + radius * Math.sin(Math.PI * 0.32)} ${136 - radius * Math.cos(Math.PI * 0.32)}`}
                fill="none"
                stroke="var(--line-strong)"
                strokeWidth="1"
                strokeDasharray={idx % 2 === 0 ? "3 3" : undefined}
              />
              <text
                x={154}
                y={136 - radius + 11}
                fontSize="8.5"
                fill="var(--fg-3)"
                fontFamily="var(--font-mono), monospace"
              >
                {(idx + 1) * 2}m
              </text>
            </g>
          ))}
          {/* Left / Center / Right guidelines */}
          <line x1="150" y1="136" x2="150" y2="20" stroke="var(--line-strong)" strokeWidth="1" strokeDasharray="2 4" />
          <line x1="150" y1="136" x2="88" y2="42" stroke="var(--line)" strokeWidth="1" />
          <line x1="150" y1="136" x2="212" y2="42" stroke="var(--line)" strokeWidth="1" />
          <text x="64" y="20" fontSize="9" fontWeight="700" fill="var(--fg-3)" textAnchor="middle">L</text>
          <text x="150" y="14" fontSize="9" fontWeight="700" fill="var(--fg-3)" textAnchor="middle">AHEAD</text>
          <text x="236" y="20" fontSize="9" fontWeight="700" fill="var(--fg-3)" textAnchor="middle">R</text>

          {/* Detected object blips */}
          {blips.map((b) => (
            <g key={b.id}>
              {(b.approaching || b.isMatch) && (
                <circle cx={b.x} cy={b.y} r="11" fill="none" stroke={b.color} strokeWidth="1.6" opacity="0.7" />
              )}
              <circle cx={b.x} cy={b.y} r={b.isHazard || b.isMatch ? "6" : "4.8"} fill={b.color} stroke="#070b14" strokeWidth="1.4" />
              <text
                x={b.x}
                y={b.y - 9}
                fontSize="9"
                fontWeight="700"
                fill="var(--fg)"
                textAnchor="middle"
                fontFamily="var(--font-sans), sans-serif"
              >
                {b.label}
              </text>
            </g>
          ))}

          {/* User origin indicator */}
          <circle cx="150" cy="136" r="6" fill="var(--accent)" />
          <circle cx="150" cy="136" r="2.2" fill="var(--accent-ink)" />
        </svg>
      </div>
    </section>
  );
}
