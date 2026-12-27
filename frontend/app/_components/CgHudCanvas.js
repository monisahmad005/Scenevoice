"use client";

import { useEffect, useRef } from "react";
import { BOX_COLORS, position } from "../_lib/narration";

// Standard MediaPipe 21-point hand skeleton bone connections.
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // index
  [5, 9], [9, 10], [10, 11], [11, 12],  // middle
  [9, 13], [13, 14], [14, 15], [15, 16],// ring
  [13, 17], [17, 18], [18, 19], [19, 20], // pinky
  [0, 17],
];

// Perceptually smooth proximity color ramp (far cool indigo -> mid teal -> close amber -> urgent coral).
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
  return [255, Math.round(175 - t * 105), Math.round(45 + t * 40), 0.40 + t * 0.18];
}

function drawDepthHeatmap(ctx, grid, destX, destY, destW, destH) {
  if (!Array.isArray(grid) || !grid.length || !Array.isArray(grid[0])) return;
  const gh = grid.length;
  const gw = grid[0].length;
  // Render to tiny offscreen canvas, then draw bilinearly upscaled for buttery smooth GPU-friendly shading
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

function drawHandOverlay(ctx, gestureState, destX, destY, destW, destH) {
  const landmarks = gestureState?.landmarks;
  if (!landmarks?.length) return;

  ctx.save();
  // Bones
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

  // Joints
  const radius = Math.max(3, destW / 180);
  for (let i = 0; i < landmarks.length; i += 1) {
    const pt = landmarks[i];
    const px = destX + pt.x * destW;
    const py = destY + pt.y * destH;
    ctx.beginPath();
    ctx.fillStyle = i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20 ? "#ffd84d" : "#ffffff";
    ctx.arc(px, py, radius, 0, Math.PI * 2);
    ctx.fill();
  }

  // Radial hold-to-confirm progress ring around palm center (landmark 9)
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

/**
 * DPR-scaled Computer Graphics HUD overlay layered precisely over an object-contain frame.
 * Supports smooth bilinear depth heatmap, tracked boxes with distance/clock tags & approach
 * arrows, OCR text boxes, and live 21-point MediaPipe hand skeleton + radial hold ring.
 */
export default function CgHudCanvas({ overlay, hudMode = "all", highlight = null, findTarget = "", gestureState = null }) {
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
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      if (hudMode === "off" && !gestureState?.landmarks?.length) return;

      const frame = overlay?.frame || { w: 16, h: 9 };
      const scale = Math.min(cw / frame.w, ch / frame.h);
      const dw = frame.w * scale;
      const dh = frame.h * scale;
      const dx = (cw - dw) / 2;
      const dy = (ch - dh) / 2;

      // 1. Bilinear depth/proximity heatmap
      if ((hudMode === "depth" || hudMode === "all") && overlay?.depth_grid?.length) {
        drawDepthHeatmap(ctx, overlay.depth_grid, dx, dy, dw, dh);
      }

      // 2. Tracked object & OCR boxes with metric distance, clock direction & approach vector
      if (hudMode === "boxes" || hudMode === "all") {
        const textItems = overlay?.text || [];
        ctx.save();
        for (const item of textItems) {
          const [tx, ty, tw, th] = item.box || [];
          if (!tw || !th) continue;
          const rx = dx + tx * scale;
          const ry = dy + ty * scale;
          const rw = tw * scale;
          const rh = th * scale;
          ctx.fillStyle = "rgba(255,199,106,0.14)";
          ctx.fillRect(rx, ry, rw, rh);
          ctx.setLineDash([6, 4]);
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#FFC76A";
          ctx.strokeRect(rx, ry, rw, rh);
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
          const tag = `${object.label} · ${where.distance_m.toFixed(1)}m · ${Math.round((object.confidence || 0) * 100)}%`;

          ctx.save();
          ctx.globalAlpha = dimmed ? 0.28 : object.confirmed === false ? 0.55 : 1;

          // Subtle outline halo for contrast on bright/dark video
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

          if (highlight === index || object.approaching || isMatch) {
            ctx.fillStyle = `${color}26`;
            ctx.fill();
          }

          // Label pill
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

          // Approach indicator chevron at top-right corner
          if (object.approaching) {
            ctx.fillStyle = "#ff5c72";
            ctx.beginPath();
            ctx.arc(rx + rw - 10, ry + 10, 7, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = "#fff";
            ctx.font = "900 10px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("!", rx + rw - 10, ry + 10.5);
          }
          ctx.restore();
        });
      }

      // 3. Hand skeleton overlay (always rendered when hand tracking is active)
      if (gestureState?.landmarks?.length) {
        drawHandOverlay(ctx, gestureState, dx, dy, dw, dh);
      }
    };

    render();
    const ro = new ResizeObserver(render);
    ro.observe(parent);
    return () => ro.disconnect();
  }, [overlay, hudMode, highlight, findTarget, gestureState]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full"
    />
  );
}
