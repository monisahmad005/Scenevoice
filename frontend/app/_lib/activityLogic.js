// Pure JS human pose & activity classification logic (no browser globals).
// Unit-tested with `node --test` against synthetic MediaPipe 33-point landmarks.

/*
 * Role: Pure rule-based classifier over MediaPipe PoseLandmarker 33-point normalized landmarks (x, y in [0, 1]).
 * Precedence (safety-first): fallen -> waving -> both_hands_up -> raising_right/left_hand
 *   -> reaching_out -> approaching / moving_away / walking_left/right -> bending_down -> sitting -> standing.
 * Horizontal zones use frame thirds (< 0.36 left, > 0.64 right, else center) anchored at hip midpoint (or shoulder fallback).
 */
function dist(a, b) {
  if (!a || !b) return 0;
  return Math.hypot((a.x || 0) - (b.x || 0), (a.y || 0) - (b.y || 0));
}

function visible(pt, minVis = 0.35) {
  return Boolean(pt && (pt.visibility == null || pt.visibility >= minVis));
}

export function describeActivity(action, zone = "center") {
  const where = zone === "center" ? "straight ahead" : `on your ${zone}`;
  switch (action) {
    case "waving":
      return `A person ${where} is waving at you.`;
    case "both_hands_up":
      return `A person ${where} raised both hands.`;
    case "raising_right_hand":
      return `A person ${where} raised their right hand.`;
    case "raising_left_hand":
      return `A person ${where} raised their left hand.`;
    case "reaching_out":
      return `A person ${where} is reaching forward.`;
    case "fallen":
      return `Warning: a person ${where} appears to be lying down or may have fallen.`;
    case "bending_down":
      return `A person ${where} is bending down.`;
    case "sitting":
      return `A person ${where} appears to be sitting.`;
    case "walking_right":
      return `A person is moving right across your view.`;
    case "walking_left":
      return `A person is moving left across your view.`;
    case "approaching":
      return `Someone is walking toward you ${where}.`;
    case "moving_away":
      return `A person ${where} is moving away.`;
    case "moving":
      return `Movement detected ${where}.`;
    case "standing":
      return `A person is standing still ${where}.`;
    default:
      return "";
  }
}

export function activityShortLabel(action) {
  const labels = {
    waving: "Waving",
    both_hands_up: "Hands up",
    raising_right_hand: "Right hand raised",
    raising_left_hand: "Left hand raised",
    reaching_out: "Reaching out",
    fallen: "Fall / lying down",
    bending_down: "Bending down",
    sitting: "Sitting",
    walking_right: "Moving right",
    walking_left: "Moving left",
    approaching: "Approaching",
    moving_away: "Moving away",
    moving: "Moving",
    standing: "Standing",
  };
  return labels[action] || "";
}

/**
 * Classify a single frame's MediaPipe 33-point pose landmarks + short history.
 *
 * history items: { cx, shoulderSpan, torsoH, lWristX, rWristX, lWristY, rWristY, t }
 * Returns { action, zone, confidence, hipCenter, shoulderSpan, torsoH, metrics }.
 */
export function classifyPoseActivity(landmarks, history = [], now = 0) {
  if (!Array.isArray(landmarks) || landmarks.length < 29) {
    return { action: "unknown", zone: "center", confidence: 0 };
  }

  const lShoulder = landmarks[11];
  const rShoulder = landmarks[12];
  const lElbow = landmarks[13];
  const rElbow = landmarks[14];
  const lWrist = landmarks[15];
  const rWrist = landmarks[16];
  const lHip = landmarks[23];
  const rHip = landmarks[24];
  const lKnee = landmarks[25];
  const rKnee = landmarks[26];
  const lAnkle = landmarks[27];
  const rAnkle = landmarks[28];

  const hasShoulders = visible(lShoulder, 0.3) && visible(rShoulder, 0.3);
  const hasHips = visible(lHip, 0.25) && visible(rHip, 0.25);

  const shoulderMid = hasShoulders
    ? { x: (lShoulder.x + rShoulder.x) / 2, y: (lShoulder.y + rShoulder.y) / 2 }
    : lShoulder || rShoulder;
  const hipMid = hasHips
    ? { x: (lHip.x + rHip.x) / 2, y: (lHip.y + rHip.y) / 2 }
    : { x: shoulderMid.x, y: shoulderMid.y + 0.25 };

  const cx = hasHips ? hipMid.x : shoulderMid.x;
  const zone = cx < 0.36 ? "left" : cx > 0.64 ? "right" : "center";

  const shoulderSpan = hasShoulders ? Math.max(0.05, dist(lShoulder, rShoulder)) : 0.16;
  const torsoDx = shoulderMid.x - hipMid.x;
  const torsoDy = hipMid.y - shoulderMid.y; // positive when upright
  const torsoH = Math.max(0.05, Math.hypot(torsoDx, torsoDy));
  // Angle from vertical (0 deg = upright, 90 deg = horizontal): >= 58 deg flags a fall, 30..58 deg flags bending.
  const torsoAngleDeg = (Math.atan2(Math.abs(torsoDx), Math.max(0.001, torsoDy)) * 180) / Math.PI;

  const sample = {
    cx,
    shoulderSpan,
    torsoH,
    lWristX: visible(lWrist, 0.3) ? lWrist.x : null,
    rWristX: visible(rWrist, 0.3) ? rWrist.x : null,
    lWristY: visible(lWrist, 0.3) ? lWrist.y : null,
    rWristY: visible(rWrist, 0.3) ? rWrist.y : null,
    t: now,
  };

  // 1. Fall / lying down detection (high priority safety check)
  if (hasShoulders && hasHips && torsoAngleDeg >= 58) {
    return { action: "fallen", zone, confidence: 0.88, sample };
  }

  // 2. Hand raises & waving (works great even when only upper body is in webcam view!)
  const lRaised = visible(lWrist, 0.3) && visible(lShoulder, 0.3) && lWrist.y < lShoulder.y - torsoH * 0.16;
  const rRaised = visible(rWrist, 0.3) && visible(rShoulder, 0.3) && rWrist.y < rShoulder.y - torsoH * 0.16;

  // Detect waving by counting horizontal wrist direction reversals while hand is raised
  const recent = history.filter((h) => now - h.t <= 950);
  const isOscillating = (key) => {
    const xs = recent.map((h) => h[key]).filter((v) => typeof v === "number");
    if (xs.length < 4) return false;
    let totalTravel = 0;
    let reversals = 0;
    let prevSign = 0;
    for (let i = 1; i < xs.length; i += 1) {
      const dx = xs[i] - xs[i - 1];
      totalTravel += Math.abs(dx);
      if (Math.abs(dx) >= 0.014) {
        const sign = dx > 0 ? 1 : -1;
        if (prevSign && sign !== prevSign) reversals += 1;
        prevSign = sign;
      }
    }
    // Scale travel by shoulderSpan so waving stays distance-invariant; 0.014 dx filters landmark jitter.
    return reversals >= 1 && totalTravel >= shoulderSpan * 0.42;
  };

  if ((lRaised && isOscillating("lWristX")) || (rRaised && isOscillating("rWristX"))) {
    return { action: "waving", zone, confidence: 0.86, sample };
  }
  if (lRaised && rRaised) {
    return { action: "both_hands_up", zone, confidence: 0.85, sample };
  }
  if (rRaised) {
    return { action: "raising_right_hand", zone, confidence: 0.82, sample };
  }
  if (lRaised) {
    return { action: "raising_left_hand", zone, confidence: 0.82, sample };
  }

  // 3. Reaching out forward/sideways (arm stretched wide beyond shoulder width)
  const rReach =
    visible(rWrist, 0.35) && visible(rElbow, 0.3) && dist(rWrist, rShoulder) > shoulderSpan * 1.45 && Math.abs(rWrist.y - rShoulder.y) < torsoH * 0.55;
  const lReach =
    visible(lWrist, 0.35) && visible(lElbow, 0.3) && dist(lWrist, lShoulder) > shoulderSpan * 1.45 && Math.abs(lWrist.y - lShoulder.y) < torsoH * 0.55;
  if (rReach || lReach) {
    return { action: "reaching_out", zone, confidence: 0.72, sample };
  }

  // 4. Whole-body movement over recent ~0.6-1.1 s (approaching, moving away, walking left/right)
  if (recent.length >= 3) {
    const oldest = recent[0];
    const dt = Math.max(0.15, (now - oldest.t) / 1000);
    const vx = (cx - oldest.cx) / dt;
    const scaleRatio = shoulderSpan / Math.max(0.04, oldest.shoulderSpan);
    if (scaleRatio >= 1.24) {
      return { action: "approaching", zone, confidence: 0.82, sample };
    }
    if (scaleRatio <= 0.78) {
      return { action: "moving_away", zone, confidence: 0.76, sample };
    }
    if (Math.abs(vx) >= 0.16) {
      return { action: vx > 0 ? "walking_right" : "walking_left", zone, confidence: 0.80, sample };
    }
  }

  // 5. Bending down / leaning strongly forward
  if (hasShoulders && hasHips && torsoAngleDeg >= 30 && torsoAngleDeg < 58) {
    return { action: "bending_down", zone, confidence: 0.74, sample };
  }

  // 6. Sitting posture (visible knees close vertically to hips relative to torso height)
  const hasKnees = visible(lKnee, 0.35) && visible(rKnee, 0.35);
  if (hasHips && hasKnees) {
    const kneeMidY = (lKnee.y + rKnee.y) / 2;
    const thighDrop = kneeMidY - hipMid.y;
    const hasAnkles = visible(lAnkle, 0.3) || visible(rAnkle, 0.3);
    const ankleMidY = hasAnkles
      ? visible(lAnkle, 0.3) && visible(rAnkle, 0.3)
        ? (lAnkle.y + rAnkle.y) / 2
        : visible(lAnkle, 0.3)
          ? lAnkle.y
          : rAnkle.y
      : null;
    if (thighDrop < torsoH * 0.42 && thighDrop > -torsoH * 0.15 && (ankleMidY == null || ankleMidY - kneeMidY > torsoH * 0.25)) {
      return { action: "sitting", zone, confidence: 0.75, sample };
    }
  }

  return { action: "standing", zone, confidence: 0.7, sample };
}
