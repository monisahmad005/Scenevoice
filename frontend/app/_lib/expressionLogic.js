// Pure JS facial expression classification logic from MediaPipe FaceLandmarker blendshapes.
// Zero browser globals so it can be unit-tested with `node --test`.

/*
 * Role: Pure heuristic classifier mapping ARKit-compatible MediaPipe faceBlendshapes (0..1) to
 *   "smiling" | "angry" | "neutral", plus face bounding box and horizontal zone (<0.36 left, >0.64 right).
 * Scoring:
 *   - smileScore = avg(mouthSmile) + 0.12*avg(cheekSquint) - (browDown > 0.55 ? 0.18 : 0).
 *   - angryScore = max(angryBase, wideEyeScore), where rawAngry weights browDown (0.55),
 *     mouthFrown (0.20), noseSneer (0.15), mouthPress (0.10), plus eyeSquint boost when browDown >= 0.22;
 *     wideEyeScore triggers on eyeWide >= 0.38 only when not smiling (smileAvg < 0.32).
 * Decision margin: smiling requires >= 0.36 and beating angryScore by +0.05; angry requires >= 0.34
 *   and smileAvg < 0.40 so excited wide-eyed smiles stay classified as smiling.
 */
function getScore(blendshapes, name) {
  if (!Array.isArray(blendshapes)) return 0;
  const hit = blendshapes.find((c) => c.categoryName === name);
  return hit && typeof hit.score === "number" ? hit.score : 0;
}

export function expressionShortLabel(expression) {
  if (expression === "smiling") return "Smiling";
  if (expression === "angry") return "Angry";
  return "";
}

export function describeExpression(expression, zone = "center") {
  const where = zone === "center" ? "straight ahead" : `on your ${zone}`;
  if (expression === "smiling") return `A person ${where} is smiling.`;
  if (expression === "angry") return `A person ${where} looks angry.`;
  return "";
}

export function computeFaceBox(landmarks) {
  if (!Array.isArray(landmarks) || !landmarks.length) return null;
  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;
  for (const pt of landmarks) {
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }
  const padX = (maxX - minX) * 0.1;
  const padY = (maxY - minY) * 0.12;
  const x = Math.max(0, minX - padX);
  const y = Math.max(0, minY - padY);
  const x2 = Math.min(1, maxX + padX);
  const y2 = Math.min(1, maxY + padY);
  return { x, y, w: Math.max(0.05, x2 - x), h: Math.max(0.05, y2 - y), cx: (x + x2) / 2 };
}

/**
 * Classify smiling vs angry vs neutral using ARKit-compatible MediaPipe blendshapes.
 * blendshapes: array of { categoryName, score } from result.faceBlendshapes[i].categories
 * landmarks:   optional array of normalized face landmarks from result.faceLandmarks[i]
 */
export function classifyExpression(blendshapes, landmarks = null) {
  const smileL = getScore(blendshapes, "mouthSmileLeft");
  const smileR = getScore(blendshapes, "mouthSmileRight");
  const cheekL = getScore(blendshapes, "cheekSquintLeft");
  const cheekR = getScore(blendshapes, "cheekSquintRight");

  const browDownL = getScore(blendshapes, "browDownLeft");
  const browDownR = getScore(blendshapes, "browDownRight");
  const frownL = getScore(blendshapes, "mouthFrownLeft");
  const frownR = getScore(blendshapes, "mouthFrownRight");
  const sneerL = getScore(blendshapes, "noseSneerLeft");
  const sneerR = getScore(blendshapes, "noseSneerRight");
  const pressL = getScore(blendshapes, "mouthPressLeft");
  const pressR = getScore(blendshapes, "mouthPressRight");
  const eyeSquintL = getScore(blendshapes, "eyeSquintLeft");
  const eyeSquintR = getScore(blendshapes, "eyeSquintRight");
  const eyeWideL = getScore(blendshapes, "eyeWideLeft");
  const eyeWideR = getScore(blendshapes, "eyeWideRight");

  const smileAvg = (smileL + smileR) / 2;
  const cheekAvg = (cheekL + cheekR) / 2;
  const browDown = (browDownL + browDownR) / 2;
  const mouthFrown = (frownL + frownR) / 2;
  const noseSneer = (sneerL + sneerR) / 2;
  const mouthPress = (pressL + pressR) / 2;
  const eyeSquint = (eyeSquintL + eyeSquintR) / 2;
  const eyeWide = (eyeWideL + eyeWideR) / 2;

  // Smile score boosted gently by cheek squint, damped if brows are strongly furrowed.
  const browPenalty = browDown > 0.55 ? 0.18 : 0;
  const smileScore = Math.max(0, Math.min(1, smileAvg + cheekAvg * 0.12 - browPenalty));

  // Angry score anchored by furrowed brows (with frown/sneer/press/squint) or wide-open eyes when not smiling.
  const squintBoost = browDown >= 0.22 ? eyeSquint * 0.08 : 0;
  const rawAngry = 0.55 * browDown + 0.2 * mouthFrown + 0.15 * noseSneer + 0.1 * mouthPress + squintBoost;
  const angryBase = browDown >= 0.42 && smileAvg < 0.25 ? Math.max(rawAngry, browDown * 0.85) : rawAngry;
  const wideEyeScore = smileAvg < 0.32 && eyeWide >= 0.38 ? Math.min(1, eyeWide * 1.1) : 0;
  const angryScore = Math.max(0, Math.min(1, Math.max(angryBase, wideEyeScore)));

  const box = computeFaceBox(landmarks);
  const cx = box?.cx ?? 0.5;
  const zone = cx < 0.36 ? "left" : cx > 0.64 ? "right" : "center";

  let expression = "neutral";
  let confidence = 0.6;

  if (smileScore >= 0.36 && smileScore >= angryScore + 0.05) {
    expression = "smiling";
    confidence = Math.min(0.99, 0.5 + smileScore * 0.5);
  } else if (angryScore >= 0.34 && smileAvg < 0.4) {
    expression = "angry";
    confidence = Math.min(0.99, 0.5 + angryScore * 0.5);
  }

  return {
    expression,
    label: expressionShortLabel(expression),
    zone,
    confidence: Number(confidence.toFixed(2)),
    smileScore: Number(smileScore.toFixed(2)),
    angryScore: Number(angryScore.toFixed(2)),
    box,
    spoken: describeExpression(expression, zone),
  };
}
