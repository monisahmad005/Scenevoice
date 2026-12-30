// Pure JS head pose & head movement tracking from MediaPipe FaceLandmarker 478-point landmarks.
// Zero browser globals so it can be unit-tested with `node --test`.

/*
 * Geometry: 3D-free pose ratios using canonical FaceMesh indices 1 (nose tip), 10 (forehead),
 *   152 (chin), 234/454 (cheeks), and 33/263 (outer eye corners).
 * Unmirrored camera convention: facing the lens, the subject's right maps to image-left (negative
 *   yaw/roll) and their left maps to image-right (positive yaw/roll), so semantic labels flip the sign
 *   relative to raw coordinates (e.g., yaw <= -0.26 -> turned_right, rollDeg <= -18 -> tilted_right).
 * Oscillation (shaking/nodding): requires >= 4 samples spanning >= 360 ms inside a 1.6 s window,
 *   >= 2 hysteresis-gated direction reversals, minimum range (0.28 yaw / 0.22 pitch), and axis dominance.
 */
const HISTORY_WINDOW_MS = 1600;
const MAX_HISTORY = 12;

export const HEAD_SHORT_LABELS = {
  centered: "",
  nodding: "Nodding",
  shaking: "Shaking head",
  turned_left: "Head left",
  turned_right: "Head right",
  looking_up: "Looking up",
  looking_down: "Looking down",
  tilted_left: "Head tilted left",
  tilted_right: "Head tilted right",
};

export function headShortLabel(action) {
  return HEAD_SHORT_LABELS[action] || "";
}

export function describeHeadMovement(action, zone = "center") {
  const where = zone === "center" ? "straight ahead" : `on your ${zone}`;
  switch (action) {
    case "nodding":
      return `A person ${where} is nodding.`;
    case "shaking":
      return `A person ${where} is shaking their head.`;
    case "turned_left":
      return `A person ${where} turned their head left.`;
    case "turned_right":
      return `A person ${where} turned their head right.`;
    case "looking_up":
      return `A person ${where} is looking up.`;
    case "looking_down":
      return `A person ${where} is looking down.`;
    case "tilted_left":
      return `A person ${where} tilted their head left.`;
    case "tilted_right":
      return `A person ${where} tilted their head right.`;
    default:
      return "";
  }
}

/**
 * Estimate head yaw (left/right), pitch (up/down), and roll (tilt deg) from
 * canonical MediaPipe FaceMesh landmarks:
 *   1: nose tip, 10: forehead, 152: chin, 234/454: cheeks, 33/263: outer eye corners.
 */
export function estimateHeadPose(landmarks) {
  if (!Array.isArray(landmarks) || landmarks.length < 455) return null;
  const nose = landmarks[1];
  const forehead = landmarks[10];
  const chin = landmarks[152];
  const cheekA = landmarks[234];
  const cheekB = landmarks[454];
  const eyeA = landmarks[33];
  const eyeB = landmarks[263];
  if (!nose || !forehead || !chin || !cheekA || !cheekB) return null;

  const faceW = Math.max(0.05, Math.hypot(cheekB.x - cheekA.x, cheekB.y - cheekA.y));
  const faceH = Math.max(0.05, Math.hypot(chin.x - forehead.x, chin.y - forehead.y));
  const midCheekX = (cheekA.x + cheekB.x) / 2;
  const midFaceY = (forehead.y + chin.y) / 2;

  // Unmirrored camera coordinates: negative yaw = frame left, positive yaw = frame right.
  const yaw = (nose.x - midCheekX) / (faceW * 0.5);
  // MediaPipe nose tip naturally sits slightly below the forehead-chin midpoint (~0.08).
  const pitch = (nose.y - midFaceY) / (faceH * 0.5) - 0.08;

  let rollDeg = 0;
  if (eyeA && eyeB) {
    const leftE = eyeA.x <= eyeB.x ? eyeA : eyeB;
    const rightE = eyeA.x <= eyeB.x ? eyeB : eyeA;
    rollDeg = (Math.atan2(rightE.y - leftE.y, rightE.x - leftE.x) * 180) / Math.PI;
  }

  return {
    yaw: Number(yaw.toFixed(3)),
    pitch: Number(pitch.toFixed(3)),
    rollDeg: Number(rollDeg.toFixed(1)),
    nose: { x: nose.x, y: nose.y },
    faceW,
  };
}

// Anchor-based hysteresis: only advances `anchor` once displacement crosses `minStep`
// (0.09 yaw, 0.075 pitch), filtering frame-to-frame landmark jitter from counting as nod/shake reversals.
function countReversals(values, minStep) {
  let lastDir = 0;
  let anchor = values[0];
  let reversals = 0;
  for (let i = 1; i < values.length; i += 1) {
    const delta = values[i] - anchor;
    if (Math.abs(delta) >= minStep) {
      const dir = delta > 0 ? 1 : -1;
      if (lastDir !== 0 && dir !== lastDir) reversals += 1;
      lastDir = dir;
      anchor = values[i];
    }
  }
  return reversals;
}

/**
 * Classify dynamic head movements (nodding, shaking) and static head poses
 * (turned left/right, looking up/down, tilted left/right) from face landmarks + history.
 */
export function classifyHeadMovement(landmarks, history = [], now = 0, zone = "center") {
  const pose = estimateHeadPose(landmarks);
  if (!pose) {
    return {
      action: "centered",
      label: "",
      spoken: "",
      dynamic: false,
      yaw: 0,
      pitch: 0,
      rollDeg: 0,
      nose: null,
      sample: null,
    };
  }

  const sample = { t: now, yaw: pose.yaw, pitch: pose.pitch, rollDeg: pose.rollDeg };
  const recent = history.filter((s) => now - s.t <= HISTORY_WINDOW_MS).slice(-(MAX_HISTORY - 1));
  recent.push(sample);

  let action = "centered";
  let dynamic = false;

  if (recent.length >= 4 && recent[recent.length - 1].t - recent[0].t >= 360) {
    const yaws = recent.map((s) => s.yaw);
    const pitches = recent.map((s) => s.pitch);
    const yawRange = Math.max(...yaws) - Math.min(...yaws);
    const pitchRange = Math.max(...pitches) - Math.min(...pitches);
    const yawRev = countReversals(yaws, 0.09);
    const pitchRev = countReversals(pitches, 0.075);

    // Axis-dominance ratio (1.2x yaw / 1.15x pitch) prevents diagonal drift from misclassifying nod vs shake.
    if (yawRev >= 2 && yawRange >= 0.28 && yawRange >= pitchRange * 1.2) {
      action = "shaking";
      dynamic = true;
    } else if (pitchRev >= 2 && pitchRange >= 0.22 && pitchRange >= yawRange * 1.15) {
      action = "nodding";
      dynamic = true;
    }
  }

  if (action === "centered") {
    // Facing the unmirrored camera, the person's right is image-left (negative yaw/roll),
    // and their left is image-right (positive yaw/roll). Keep raw yaw/pitch for the HUD arrow.
    if (pose.yaw <= -0.26) action = "turned_right";
    else if (pose.yaw >= 0.26) action = "turned_left";
    else if (pose.pitch <= -0.18) action = "looking_up";
    else if (pose.pitch >= 0.2) action = "looking_down";
    else if (pose.rollDeg <= -18) action = "tilted_right";
    else if (pose.rollDeg >= 18) action = "tilted_left";
  }

  return {
    action,
    label: headShortLabel(action),
    spoken: describeHeadMovement(action, zone),
    dynamic,
    yaw: pose.yaw,
    pitch: pose.pitch,
    rollDeg: pose.rollDeg,
    nose: pose.nose,
    sample,
  };
}
