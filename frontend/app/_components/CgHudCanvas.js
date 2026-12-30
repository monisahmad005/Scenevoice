"use client";

/**
 * Canvas 2D HUD overlay drawn atop the viewfinder (aligned to `object-contain` video/image).
 * Color legend:
 * - Objects: rotating `BOX_COLORS` palette; `#ffe600` yellow = find target; `#ff5c72` red = approaching hazard.
 *   Unconfirmed tracks (`confirmed === false`) render dashed at 55% alpha.
 * - OCR text boxes: `#FFC76A` amber dashed outline with translucent fill.
 * - Depth heatmap: blue (far) -> cyan/green (mid) -> orange/red (near).
 * - Motion fallback: `#ffd84d` yellow dashed region + direction arrow (only when no pose skeleton exists).
 * - Pose skeleton: `#b3a6ff` iris (primary person), `#56b4e9` sky (secondary), `#ff5c72` red (fallen/approaching),
 *   `#ffd84d` wrists.
 * - Expression & head pose: `#2bc48a` green (smiling), `#ff5c72` red (angry), `#56b4e9` sky (head arrow/pill).
 * - Hand gestures: `#4fe3c1` mint skeleton + palm dwell progress ring, `#ffd84d` wrist & fingertips.
 */

import { useEffect, useRef } from "react";
import { BOX_COLORS, position } from "../_lib/narration";

// Standard MediaPipe 21-point hand skeleton connections.
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// MediaPipe 33-point full-body pose skeleton connections.
const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [15, 17], [15, 19], [16, 18], [16, 20],
];

// Piecewise-linear RGBA ramp for normalized depth proximity in [0, 1] (far -> near).
// Alpha rises with proximity so nearby obstacles draw stronger visual emphasis.
function heatColor(value) {
  const v = Math.max(0, Math.min(1, value));
  if (v < 0.33) {
    const t = v / 0.33;
    return [Math.round(30 + t * 10), Math.round(60 + t * 140), Math.round(145 + t * 55), 0.14 + t * 0.16];
  }
  if (v < 0.66) {
    const t = (v - 0.33) / 0.33;
    return [Math.round(40 + t * 210), Math.round(200 - t * 25), Math.round(200 - t * 155), 0.28 + t * 0.14];
  }
  const t = (v - 0.66) / 0.34;
  return [255, Math.round(175 - t * 105), Math.round(45 + t * 40), 0.4 + t * 0.18];
}

// Renders the coarse backend depth grid onto an offscreen canvas, then blits it with
// high-quality bilinear smoothing across the fitted frame rectangle (destX..destW).
function drawDepthHeatmap(ctx, grid, destX, destY, destW, destH) {
  if (!Array.isArray(grid) || !grid.length || !Array.isArray(grid[0])) return;
  const gh = grid.length;
  const gw = grid[0].length;
  const off = document.createElement("canvas");
  off.width = gw;
  off.height = gh;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(gw, gh);
  const data = imgData.data;
  for (let r = 0; r < gh; r += 1) {
    for (let c = 0; c < gw; c += 1) {
      const [cr, cg, cb, ca] = heatColor(grid[r][c] || 0);
      const idx = (r * gw + c) * 4;
      data[idx] = cr;
      data[idx + 1] = cg;
      data[idx + 2] = cb;
      data[idx + 3] = Math.round(ca * 255);
    }
  }
  octx.putImageData(imgData, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, destX, destY, destW, destH);
  ctx.restore();
}

// Offline pixel-diff motion box using normalized [0..1] coordinates mapped into the frame rect,
// with a centered horizontal arrow showing left/right movement direction.
function drawMotionRegion(ctx, motionState, destX, destY, destW, destH) {
  if (!motionState?.active || !motionState.box) return;
  const { x, y, w, h } = motionState.box;
  const rx = destX + x * destW;
  const ry = destY + y * destH;
  const rw = w * destW;
  const rh = h * destH;
  ctx.save();
  ctx.strokeStyle = "rgba(255, 216, 77, 0.85)";
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  ctx.strokeRect(rx, ry, rw, rh);
  ctx.setLineDash([]);
  if (motionState.direction) {
    const cx = rx + rw / 2;
    const cy = ry + rh / 2;
    const dir = motionState.direction === "right" ? 1 : -1;
    ctx.strokeStyle = "#ffd84d";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(cx - dir * 18, cy);
    ctx.lineTo(cx + dir * 22, cy);
    ctx.lineTo(cx + dir * 13, cy - 8);
    ctx.moveTo(cx + dir * 22, cy);
    ctx.lineTo(cx + dir * 13, cy + 8);
    ctx.stroke();
  }
  ctx.restore();
}

// Draws normalized MediaPipe 33-point pose skeletons; joints with visibility < 0.25 are skipped
// to avoid jittery occluded limbs, and wrists (15, 16) are tinted yellow for waving clarity.
function drawPoseOverlay(ctx, poseState, destX, destY, destW, destH) {
  const poses = poseState?.poses;
  if (!poses?.length) return;
  ctx.save();
  poses.forEach((landmarks, pIdx) => {
    const isUrgent = poseState.action === "fallen" || poseState.action === "approaching";
    const boneColor = isUrgent ? "#ff5c72" : pIdx === 0 ? "#b3a6ff" : "#56b4e9";
    ctx.strokeStyle = boneColor;
    ctx.lineWidth = Math.max(2.5, destW / 210);
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [a, b] of POSE_CONNECTIONS) {
      const la = landmarks[a];
      const lb = landmarks[b];
      if (!la || !lb) continue;
      if ((la.visibility != null && la.visibility < 0.25) || (lb.visibility != null && lb.visibility < 0.25)) continue;
      ctx.moveTo(destX + la.x * destW, destY + la.y * destH);
      ctx.lineTo(destX + lb.x * destW, destY + lb.y * destH);
    }
    ctx.stroke();

    const r = Math.max(3, destW / 180);
    for (let i = 11; i <= 28; i += 1) {
      const pt = landmarks[i];
      if (!pt || (pt.visibility != null && pt.visibility < 0.25)) continue;
      ctx.beginPath();
      ctx.fillStyle = i === 15 || i === 16 ? "#ffd84d" : "#ffffff";
      ctx.arc(destX + pt.x * destW, destY + pt.y * destH, r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Activity label badge hovering above primary person's shoulders
    if (pIdx === 0 && poseState.label) {
      const ls = landmarks[11];
      const rs = landmarks[12];
      const anchorX = ls && rs ? ((ls.x + rs.x) / 2) * destW + destX : destX + destW / 2;
      const anchorY = ls && rs ? Math.min(ls.y, rs.y) * destH + destY - 22 : destY + 34;
      const tag = `Activity: ${poseState.label}`;
      ctx.font = `700 ${Math.max(12, Math.min(16, Math.round(destW / 44)))}px var(--font-sans), sans-serif`;
      const tw = ctx.measureText(tag).width + 18;
      const th = 26;
      const bx = Math.max(destX + 4, Math.min(destX + destW - tw - 4, anchorX - tw / 2));
      const by = Math.max(destY + 4, anchorY - th / 2);
      ctx.fillStyle = isUrgent ? "#ff5c72" : "rgba(11, 17, 32, 0.9)";
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, th, 8);
      ctx.fill();
      ctx.strokeStyle = isUrgent ? "#fff" : "#b3a6ff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = isUrgent ? "#fff" : "#e5ddff";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(tag, bx + tw / 2, by + th / 2 + 0.5);
    }
  });
  ctx.restore();
}

// Draws the 21-point MediaPipe hand skeleton and a palm-centered dwell progress ring
// (starting at 12 o'clock, -π/2) while a static hold gesture charges toward activation.
function drawHandOverlay(ctx, gestureState, destX, destY, destW, destH) {
  const landmarks = gestureState?.landmarks;
  if (!landmarks?.length) return;
  ctx.save();
  ctx.lineWidth = Math.max(2, destW / 240);
  ctx.strokeStyle = "#4fe3c1";
  ctx.lineCap = "round";
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    const la = landmarks[a];
    const lb = landmarks[b];
    if (!la || !lb) continue;
    ctx.moveTo(destX + la.x * destW, destY + la.y * destH);
    ctx.lineTo(destX + lb.x * destW, destY + lb.y * destH);
  }
  ctx.stroke();
  const radius = Math.max(3, destW / 180);
  for (let i = 0; i < landmarks.length; i += 1) {
    const pt = landmarks[i];
    ctx.beginPath();
    ctx.fillStyle = i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20 ? "#ffd84d" : "#ffffff";
    ctx.arc(destX + pt.x * destW, destY + pt.y * destH, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  const palm = landmarks[9] || landmarks[0];
  if (palm && gestureState.progress > 0 && gestureState.label) {
    const cx = destX + palm.x * destW;
    const cy = destY + palm.y * destH;
    const ringR = Math.max(22, destW / 18);
    ctx.beginPath();
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.lineWidth = 6;
    ctx.arc(cx, cy, ringR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.strokeStyle = "#4fe3c1";
    ctx.lineWidth = 4;
    ctx.arc(cx, cy, ringR, -Math.PI / 2, -Math.PI / 2 + gestureState.progress * Math.PI * 2);
    ctx.stroke();
    ctx.font = `700 ${Math.max(12, Math.round(destW / 46))}px var(--font-sans), sans-serif`;
    const tag = gestureState.actionLabel || gestureState.label;
    const tw = ctx.measureText(tag).width + 16;
    ctx.fillStyle = "rgba(7,11,20,0.88)";
    ctx.beginPath();
    ctx.roundRect(cx - tw / 2, cy - ringR - 30, tw, 24, 8);
    ctx.fill();
    ctx.fillStyle = "#4fe3c1";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, cx, cy - ringR - 18);
  }
  ctx.restore();
}

// Draws face bounding boxes only for non-neutral expressions (`smiling`/`angry`) or off-center
// head pose. Projects normalized yaw/pitch into a nose-tip vector arrow and flips label pills
// inside the box when near the top or bottom edge of the fitted frame.
function drawExpressionOverlay(ctx, expressionState, destX, destY, destW, destH) {
  const faces = expressionState?.faces;
  if (!faces?.length) return;
  ctx.save();
  for (const face of faces) {
    if (!face.box) continue;
    const hasExpr = face.expression === "smiling" || face.expression === "angry";
    const head = face.head;
    const hasHead = Boolean(head && head.action && head.action !== "centered");
    if (!hasExpr && !hasHead) continue;

    const { x, y, w, h } = face.box;
    const rx = destX + x * destW;
    const ry = destY + y * destH;
    const rw = w * destW;
    const rh = h * destH;
    const color = face.expression === "angry" ? "#ff5c72" : face.expression === "smiling" ? "#2bc48a" : "#56b4e9";

    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.beginPath();
    ctx.roundRect(rx, ry, rw, rh, 12);
    ctx.stroke();

    ctx.lineWidth = 2.5;
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.roundRect(rx, ry, rw, rh, 12);
    ctx.stroke();

    ctx.font = `700 ${Math.max(12, Math.min(15, Math.round(destW / 46)))}px var(--font-sans), sans-serif`;

    if (hasExpr) {
      const pct = Math.round((face.confidence || 0) * 100);
      const tag = `${face.label} · ${pct}%`;
      const pillW = Math.min(destW - 8, ctx.measureText(tag).width + 16);
      const pillH = 24;
      const pillY = ry - pillH - 6 < destY ? ry + 6 : ry - pillH - 6;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(rx, pillY, pillW, pillH, 7);
      ctx.fill();
      ctx.fillStyle = face.expression === "angry" ? "#ffffff" : "#04210f";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(tag, rx + 8, pillY + pillH / 2 + 0.5, pillW - 14);
    }

    if (hasHead) {
      if (head.nose) {
        const nx = destX + head.nose.x * destW;
        const ny = destY + head.nose.y * destH;
        const arrowLen = Math.max(24, rw * 0.42);
        const vx = Math.max(-1, Math.min(1, head.yaw * 1.9)) * arrowLen;
        const vy = Math.max(-1, Math.min(1, head.pitch * 1.9)) * arrowLen;
        if (Math.hypot(vx, vy) >= 6) {
          const tx = nx + vx;
          const ty = ny + vy;
          const angle = Math.atan2(vy, vx);
          ctx.strokeStyle = "#56b4e9";
          ctx.lineWidth = 3;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(nx, ny);
          ctx.lineTo(tx, ty);
          ctx.lineTo(tx - 9 * Math.cos(angle - 0.5), ty - 9 * Math.sin(angle - 0.5));
          ctx.moveTo(tx, ty);
          ctx.lineTo(tx - 9 * Math.cos(angle + 0.5), ty - 9 * Math.sin(angle + 0.5));
          ctx.stroke();
        }
        ctx.fillStyle = "#56b4e9";
        ctx.beginPath();
        ctx.arc(nx, ny, 4, 0, Math.PI * 2);
        ctx.fill();
      }
      const headTag = head.label || expressionState.headLabel;
      if (headTag) {
        const pillW = Math.min(destW - 8, ctx.measureText(headTag).width + 16);
        const pillH = 24;
        const pillY = ry + rh + 6 + pillH > destY + destH ? ry + rh - pillH - 6 : ry + rh + 6;
        ctx.fillStyle = "#56b4e9";
        ctx.beginPath();
        ctx.roundRect(rx, pillY, pillW, pillH, 7);
        ctx.fill();
        ctx.fillStyle = "#071426";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(headTag, rx + 8, pillY + pillH / 2 + 0.5, pillW - 14);
      }
    }
  }
  ctx.restore();
}

// Draws all enabled HUD layers onto a DPR-capped Canvas 2D element synced to container resizes.
export default function CgHudCanvas({ overlay, hudMode = "all", highlight = null, findTarget = "", gestureState = null, poseState = null, motionState = null, expressionState = null }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    const render = () => {
      const cw = parent.clientWidth;
      const ch = parent.clientHeight;
      if (!cw || !ch) return;
      // Cap devicePixelRatio at 2 for crisp HiDPI lines without excessive GPU fill cost.
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      // Compute letterbox-aware transform matching CSS `object-contain`:
      // frame pixel coords map to (dx + x * scale, dy + y * scale) and normalized [0..1] to (dx + x * dw, dy + y * dh).
      const frame = overlay?.frame || { w: 16, h: 9 };
      const scale = Math.min(cw / frame.w, ch / frame.h);
      const dw = frame.w * scale;
      const dh = frame.h * scale;
      const dx = (cw - dw) / 2;
      const dy = (ch - dh) / 2;

      if (hudMode !== "off") {
        if ((hudMode === "depth" || hudMode === "all") && overlay?.depth_grid?.length) {
          drawDepthHeatmap(ctx, overlay.depth_grid, dx, dy, dw, dh);
        }

        if (hudMode === "boxes" || hudMode === "all") {
          const textItems = overlay?.text || [];
          ctx.save();
          for (const item of textItems) {
            const [tx, ty, tw, th] = item.box || [];
            if (!tw || !th) continue;
            const rx = dx + tx * scale;
            const ry = dy + ty * scale;
            ctx.fillStyle = "rgba(255,199,106,0.14)";
            ctx.fillRect(rx, ry, tw * scale, th * scale);
            ctx.setLineDash([6, 4]);
            ctx.lineWidth = 2;
            ctx.strokeStyle = "#FFC76A";
            ctx.strokeRect(rx, ry, tw * scale, th * scale);
            ctx.setLineDash([]);
          }
          ctx.restore();

          const objects = overlay?.objects || [];
          const lowerTarget = (findTarget || "").toLowerCase().trim();
          objects.forEach((object, index) => {
            const [ox, oy, ow, oh] = object.box || [];
            if (!ow || !oh) return;
            const rx = dx + ox * scale;
            const ry = dy + oy * scale;
            const rw = ow * scale;
            const rh = oh * scale;
            const isMatch = lowerTarget && object.label.toLowerCase().includes(lowerTarget);
            const color = object.approaching ? "#ff5c72" : isMatch ? "#ffe600" : BOX_COLORS[index % BOX_COLORS.length];
            const dimmed = highlight !== null && highlight !== index;
            const where = position(object.box, frame, object.position);
            const actTag = object.activity && object.activity !== "stationary" ? ` · ${object.activity.replace(/_/g, " ")}` : "";
            const tag = `${object.label} · ${where.distance_m.toFixed(1)}m${actTag}`;

            ctx.save();
            ctx.globalAlpha = dimmed ? 0.28 : object.confirmed === false ? 0.55 : 1;
            ctx.lineWidth = highlight === index || isMatch ? 5.5 : 4;
            ctx.strokeStyle = "rgba(0,0,0,0.6)";
            ctx.beginPath();
            ctx.roundRect(rx, ry, rw, rh, 8);
            ctx.stroke();
            ctx.lineWidth = highlight === index || isMatch ? 3 : 2.2;
            ctx.strokeStyle = color;
            if (object.confirmed === false) ctx.setLineDash([5, 5]);
            ctx.beginPath();
            ctx.roundRect(rx, ry, rw, rh, 8);
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.font = `700 ${Math.max(11, Math.min(15, Math.round(dw / 56)))}px var(--font-sans), sans-serif`;
            const pillW = Math.min(dw - 8, ctx.measureText(tag).width + 14);
            const pillH = 22;
            const pillY = ry - pillH - 4 < dy ? ry + 4 : ry - pillH - 4;
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.roundRect(rx, pillY, pillW, pillH, 6);
            ctx.fill();
            ctx.fillStyle = "#08101d";
            ctx.textBaseline = "middle";
            ctx.fillText(tag, rx + 7, pillY + pillH / 2 + 0.5, pillW - 12);
            ctx.restore();
          });
        }
      }

      // Real-time activity overlays (motion fallback + 33-point human pose skeleton)
      if (!poseState?.poses?.length && motionState?.active) {
        drawMotionRegion(ctx, motionState, dx, dy, dw, dh);
      }
      if (poseState?.poses?.length) {
        drawPoseOverlay(ctx, poseState, dx, dy, dw, dh);
      }
      if (expressionState?.faces?.length) {
        drawExpressionOverlay(ctx, expressionState, dx, dy, dw, dh);
      }
      if (gestureState?.landmarks?.length) {
        drawHandOverlay(ctx, gestureState, dx, dy, dw, dh);
      }
    };

    render();
    const ro = new ResizeObserver(render);
    ro.observe(parent);
    return () => ro.disconnect();
  }, [overlay, hudMode, highlight, findTarget, gestureState, poseState, motionState, expressionState]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full"
    />
  );
}
