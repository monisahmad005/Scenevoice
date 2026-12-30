"use client";

// 3D Binaural HRTF Spatial Audio engine (Web Audio API).
// Places detected objects at their true left/center/right azimuth and maps proximity
// to pitch & pulse loudness so blind users can hear scene layout directly in headphones.
//
// Geometry: normalized cx in [0, 1] -> pan in [-1, 1] -> azimuth [-64.8 deg, +64.8 deg] (+/-0.36*pi)
// on a forward horizontal semicircle: x = r*sin(a), z = -r*cos(a) (Web Audio -Z faces forward, r <= 6 m).
// Distance attenuation uses inverse model (ref 1 m, max 15 m, rolloff 0.8), falling back to
// StereoPannerNode or mono destination when HRTF PannerNode is unavailable.
// Timbre encodes class: sine + 15% upward chirp (Find target), sawtooth (vehicle hazard), triangle (other).

import { getAudioContext } from "./feedback";

const HAZARDS = new Set(["car", "bus", "truck", "motorcycle", "bicycle", "train"]);

function connectSpatial(ctx, source, panNorm, distM) {
  const clampedPan = Math.max(-1, Math.min(1, panNorm));
  const dist = Math.max(0.5, Math.min(12, distM || 3.5));

  if (typeof ctx.createPanner === "function") {
    const panner = ctx.createPanner();
    panner.panningModel = "HRTF";
    panner.distanceModel = "inverse";
    panner.refDistance = 1;
    panner.maxDistance = 15;
    panner.rolloffFactor = 0.8;
    // Place on a horizontal semicircle in front of the listener (angle -65 deg to +65 deg)
    // In Web Audio right-handed coords -Z is straight ahead; capping radius at 6 m keeps distant pings audible.
    const angle = clampedPan * (Math.PI * 0.36);
    const x = Math.sin(angle) * Math.min(dist, 6);
    const z = -Math.cos(angle) * Math.min(dist, 6);
    if (panner.positionX) {
      panner.positionX.value = x;
      panner.positionY.value = 0;
      panner.positionZ.value = z;
    } else {
      panner.setPosition(x, 0, z);
    }
    source.connect(panner).connect(ctx.destination);
    return panner;
  }

  if (typeof ctx.createStereoPanner === "function") {
    const panner = ctx.createStereoPanner();
    panner.pan.value = clampedPan;
    source.connect(panner).connect(ctx.destination);
    return panner;
  }

  source.connect(ctx.destination);
  return null;
}

function normalizedBox(obj, frame) {
  const [x = 0, y = 0, w = 0, h = 0] = obj?.box || [];
  const fw = frame?.w || 1;
  const fh = frame?.h || 1;
  const cx = obj?.position?.cx ?? (x + w / 2) / fw;
  const distM = obj?.position?.distance_m ?? (1.15 / Math.sqrt(Math.max((w * h) / (fw * fh), 0.005)));
  return { pan: cx * 2 - 1, distM: Math.max(0.5, Math.min(12, distM)), cx, cy: (y + h / 2) / fh };
}

/** Play one HRTF-positioned sonar ping for a detected object. */
export function pingObject(obj, frame, { duration = 0.14, volume = 0.09, target = false } = {}) {
  if (typeof window === "undefined" || !obj) return;
  const ctx = getAudioContext();
  if (!ctx) return;
  const { pan, distM } = normalizedBox(obj, frame);
  const isHazard = HAZARDS.has(obj.label);
  // Closer objects sound higher-pitched and slightly louder
  const prox = 1 - Math.min(1, (distM - 0.5) / 7.5);
  const freq = target ? 660 + prox * 420 : isHazard ? 260 + prox * 280 : 380 + prox * 380;
  const gainLevel = volume * (0.55 + prox * 0.65);

  try {
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = target ? "sine" : isHazard ? "sawtooth" : "triangle";
    osc.frequency.setValueAtTime(freq, now);
    if (target) osc.frequency.exponentialRampToValueAtTime(freq * 1.15, now + duration);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(gainLevel, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    osc.connect(gain);
    connectSpatial(ctx, gain, pan, distM);
    osc.start(now);
    osc.stop(now + duration + 0.04);
  } catch {
    // audio is optional
  }
}

/**
 * Play a gentle left-to-right spatial audio sweep across the current objects
 * so the user immediately hears what sits on the left, center, and right.
 */
export function spatialSweep(objects, frame) {
  if (typeof window === "undefined" || !objects?.length) return 0;
  const sorted = [...objects]
    .slice(0, 7)
    .sort((a, b) => normalizedBox(a, frame).cx - normalizedBox(b, frame).cx);
  sorted.forEach((obj, index) => {
    setTimeout(() => pingObject(obj, frame, { duration: 0.16, volume: 0.095 }), index * 210);
  });
  return sorted.length;
}

/** Short stereo beacon used during Find Object Mode. */
export function guidePing(targetObj, frame) {
  if (!targetObj) return;
  pingObject(targetObj, frame, { duration: 0.11, volume: 0.085, target: true });
}
