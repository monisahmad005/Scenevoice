// Turns structured analysis & tracking results into concise, spatially grounded English.
// Prefers backend pinhole distance_m & clock-face direction when present, with safe fallback.
//
// Fallback distance blends inverse-sqrt box area (0.55) with ground-plane bottom edge y2 (0.45),
// clamped to [0.4, 18] m; horizontal thirds use 0.36/0.64 and clock sectors span 10..2 o'clock.
// Ranking score = PRIORITY[label] + (8 - min(dist, 8)) + (approaching ? 4 : 0) + confidence.
// Live narration priority: approaching (merged with non-duplicate new) > new > activity > zone_change > departed.

const IRREGULAR = {
  person: "people",
  mouse: "mice",
  knife: "knives",
  sheep: "sheep",
  skis: "skis",
  scissors: "scissors",
  "wine glass": "wine glasses",
  bus: "buses",
  bench: "benches",
  couch: "couches",
  toothbrush: "toothbrushes",
  glass: "glasses",
};

export const BOX_COLORS = ["#56B4E9", "#E69F00", "#2BC48A", "#F0E442", "#CC79A7", "#4D9BFF", "#FF8A4C"];

export function plural(label) {
  if (IRREGULAR[label]) return IRREGULAR[label];
  if (/(s|x|z|ch|sh)$/.test(label)) return `${label}es`;
  if (/[^aeiou]y$/.test(label)) return `${label.slice(0, -1)}ies`;
  return `${label}s`;
}

export function withCount(label, count) {
  if (count === 1) return `${/^[aeiou]/i.test(label) ? "an" : "a"} ${label}`;
  return `${count} ${plural(label)}`;
}

export function listJoin(items) {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

function sentence(text) {
  const trimmed = String(text || "").trim();
  if (!trimmed) return "";
  const upper = trimmed[0].toUpperCase() + trimmed.slice(1);
  return /[.!?]["”’)]?$/.test(upper) ? upper : `${upper}.`;
}

function clockFromCx(cx) {
  if (cx < 0.2) return "10 o'clock";
  if (cx < 0.38) return "11 o'clock";
  if (cx <= 0.62) return "12 o'clock";
  if (cx <= 0.8) return "1 o'clock";
  return "2 o'clock";
}

/** Where an object sits in the frame, in words a listener can act on. */
export function position(box, frame, backendPos = null) {
  if (backendPos && typeof backendPos.distance_m === "number") {
    const horizontal = backendPos.horizontal || "center";
    const distance = backendPos.distance || (backendPos.distance_m < 2 ? "close" : backendPos.distance_m < 5 ? "nearby" : "far");
    const side = horizontal === "center" ? "straight ahead" : `on your ${horizontal}`;
    const dist =
      distance === "close"
        ? `close (${backendPos.distance_m.toFixed(1)} m)`
        : distance === "far"
          ? `about ${Math.round(backendPos.distance_m)} m away`
          : `about ${backendPos.distance_m.toFixed(1)} m`;
    return {
      horizontal,
      distance,
      distance_m: backendPos.distance_m,
      clock: backendPos.clock || "12 o'clock",
      phrase: `${side}, ${dist}`,
      shortPhrase: `${side}, ${backendPos.distance_m.toFixed(1)} m`,
    };
  }
  if (!box || !frame?.w || !frame?.h) {
    return { horizontal: "center", distance: "nearby", distance_m: 3.0, clock: "12 o'clock", phrase: "ahead", shortPhrase: "ahead" };
  }
  const [x, y, w, h] = box;
  const cx = (x + w / 2) / frame.w;
  const y2 = Math.min(1, (y + h) / frame.h);
  const area = (w * h) / (frame.w * frame.h);
  const horizontal = cx < 0.36 ? "left" : cx > 0.64 ? "right" : "center";
  const areaM = 1.15 / Math.sqrt(Math.max(area, 0.004));
  const groundM = 0.9 + (1 - y2) * 7.0;
  const distance_m = Math.round(Math.max(0.4, Math.min(18, 0.55 * areaM + 0.45 * groundM)) * 10) / 10;
  const distance = distance_m < 2.0 ? "close" : distance_m < 5.0 ? "nearby" : "far";
  const side = horizontal === "center" ? "straight ahead" : `on your ${horizontal}`;
  const dist = distance === "close" ? `close (${distance_m.toFixed(1)} m)` : distance === "far" ? `about ${Math.round(distance_m)} m away` : `about ${distance_m.toFixed(1)} m`;
  return { horizontal, distance, distance_m, clock: clockFromCx(cx), phrase: `${side}, ${dist}`, shortPhrase: `${side}, ${distance_m.toFixed(1)} m` };
}

export const HAZARDS = new Set(["car", "bus", "truck", "motorcycle", "bicycle", "train", "fire hydrant"]);
const PRIORITY = {
  car: 10, bus: 10, truck: 10, motorcycle: 10, bicycle: 9, train: 10,
  person: 8, dog: 7, horse: 7, "traffic light": 7, "stop sign": 7,
  chair: 5, bench: 5, couch: 4, "dining table": 4, "potted plant": 4, "fire hydrant": 6,
};

export function relevance(object, frame) {
  const where = position(object.box, frame, object.position);
  const prox = Math.max(0, 8 - Math.min(where.distance_m ?? 4, 8));
  const approachBoost = object.approaching ? 4 : 0;
  return (PRIORITY[object.label] ?? 2) + prox + approachBoost + (object.confidence || 0);
}

export function rankObjects(objects, frame) {
  return [...(objects || [])].sort((a, b) => relevance(b, frame) - relevance(a, frame));
}

export function cautionFor(objects, frame) {
  const ranked = rankObjects(objects, frame);
  const approaching = ranked.find((o) => o.approaching && HAZARDS.has(o.label));
  if (approaching) {
    const where = position(approaching.box, frame, approaching.position);
    return `Warning: ${approaching.label} approaching ${where.shortPhrase}.`;
  }
  const close = ranked.find(
    (o) => HAZARDS.has(o.label) && position(o.box, frame, o.position).distance === "close"
  );
  if (!close) return "";
  return `Caution: ${withCount(close.label, 1)} ${position(close.box, frame, close.position).phrase}.`;
}

export function groupObjects(objects) {
  const groups = new Map();
  for (const object of objects) {
    const entry = groups.get(object.label) ?? { label: object.label, count: 0 };
    entry.count += 1;
    groups.set(object.label, entry);
  }
  return [...groups.values()];
}

export function confidenceWord(score) {
  if (score >= 0.75) return "High";
  if (score >= 0.5) return "Medium";
  return "Low";
}

/** Fast Stage-1 spoken gist used while streaming OCR + VLM finish. */
export function composeObjectsGist(objects, frame) {
  if (!objects?.length) return "";
  const caution = cautionFor(objects, frame);
  if (caution) return caution;
  const top = rankObjects(objects, frame)[0];
  const where = position(top.box, frame, top.position);
  return sentence(`${withCount(top.label, 1)} ${where.shortPhrase}`);
}

export function composeNarration(result, verbosity = "short", prefs = {}) {
  const { text = [], description = "", frame } = result;
  const objects = rankObjects(result.objects || [], frame);
  const parts = [];
  const groups = groupObjects(objects);

  const caution = cautionFor(objects, frame);
  if (caution) parts.push(caution);

  if (description) parts.push(sentence(description));

  if (objects.length) {
    if (verbosity === "detailed") {
      const top = objects.slice(0, 6);
      for (const object of top) {
        const where = position(object.box, frame, object.position);
        parts.push(sentence(`${withCount(object.label, 1)} at ${where.clock}, ${where.phrase}`));
      }
      if (objects.length > top.length) parts.push(`And ${objects.length - top.length} more.`);
    } else if ((!description || result.source !== "template") && !(prefs.concise && description)) {
      const names = listJoin(groups.slice(0, 4).map((g) => withCount(g.label, g.count)));
      parts.push(description ? sentence(`Detected ${names}`) : sentence(`I can see ${names}`));
    }
  }

  if (text.length) {
    const lines = text.map((t) => t.value);
    const shown = verbosity === "detailed" || prefs.readAllText ? lines.slice(0, 8) : lines.slice(0, 2);
    parts.push(`Text reads: ${shown.map((l) => `“${l}”`).join(", ")}.`);
    if (lines.length > shown.length) parts.push(`Press R to hear all ${lines.length} text lines.`);
  }

  if (!parts.length) {
    return "I could not find anything clearly. Try moving closer, adding light, or holding the camera steady.";
  }
  return parts.join(" ");
}

function zoneWords(zone) {
  return zone === "center" ? "straight ahead" : `on your ${zone}`;
}

function activityPhrase(label, activity, zone) {
  const where = zoneWords(zone);
  switch (activity) {
    case "lying_down":
      return `Warning: ${withCount(label, 1)} ${where} appears to be lying down or fallen`;
    case "bending_or_sitting":
      return `${withCount(label, 1)} ${where} bent down or sat down`;
    case "moving_left":
      return `${withCount(label, 1)} is moving left`;
    case "moving_right":
      return `${withCount(label, 1)} is moving right`;
    case "moving_away":
      return `${withCount(label, 1)} ${where} is moving away`;
    case "approaching":
      return `${withCount(label, 1)} is approaching ${where}`;
    default:
      return `${withCount(label, 1)} ${where}`;
  }
}

/**
 * Live mode narration: handles approaching hazards, zone crossings (left -> center -> right),
 * box-derived activity changes (bending/sitting/falling/moving), departures, and new objects.
 */
export function composeChange(events, objects, frame) {
  if (!Array.isArray(events) || !events.length) return "";

  const added = events.filter((e) => e.type === "new").slice(0, 3);
  const addedText = added.length
    ? `Now in view: ${listJoin(added.map((e) => `${withCount(e.label, 1)} ${position(null, frame, e.position).shortPhrase}`))}`
    : "";

  const approaching = events.find((e) => e.type === "approaching");
  if (approaching) {
    const where = position(null, frame, approaching.position);
    const base = `Warning: ${approaching.label} approaching ${where.shortPhrase}`;
    const extraNew = added.filter((e) => e.track_id !== approaching.track_id);
    if (extraNew.length) {
      const names = listJoin(extraNew.map((e) => `${withCount(e.label, 1)} ${position(null, frame, e.position).shortPhrase}`));
      return sentence(`${base}. Also in view: ${names}`);
    }
    return sentence(base);
  }

  // Prioritize newly appearing objects ahead of routine activity/zone updates so they are never dropped.
  if (addedText) return sentence(addedText);

  const activity = events.find((e) => e.type === "activity");
  if (activity) {
    const zone = activity.position?.horizontal || "center";
    return sentence(activityPhrase(activity.label, activity.activity, zone));
  }

  const moved = events.find((e) => e.type === "zone_change");
  if (moved) {
    return sentence(`${moved.label} moved from ${zoneWords(moved.from)} to ${zoneWords(moved.to)}`);
  }

  const departed = events.find((e) => e.type === "departed");
  if (departed) {
    return sentence(`${departed.label} ${zoneWords(departed.position?.horizontal || "center")} is no longer in view`);
  }

  return "";
}

/** Answer local spatial voice questions ("left", "right", "closest", "hazards", "people") instantly. */
export function composeSpatialQuery(queryKind, objects, frame) {
  if (!objects?.length) return "I do not see any objects yet. Describe the scene or turn on live mode first.";
  const ranked = rankObjects(objects, frame);

  if (queryKind === "people") {
    const people = ranked.filter((o) => o.label === "person");
    if (!people.length) return "No people are currently detected in front of you.";
    const items = people.slice(0, 3).map((p) => {
      const w = position(p.box, frame, p.position);
      return `${w.phrase}${p.activity && p.activity !== "stationary" ? `, ${p.activity.replace(/_/g, " ")}` : ""}`;
    });
    return sentence(`I see ${withCount("person", people.length)}: ${listJoin(items)}`);
  }

  if (queryKind === "left" || queryKind === "right") {
    const sideObjs = ranked.filter((o) => position(o.box, frame, o.position).horizontal === queryKind);
    if (!sideObjs.length) return `Nothing detected on your ${queryKind}.`;
    const items = sideObjs.slice(0, 3).map((o) => {
      const w = position(o.box, frame, o.position);
      return `${withCount(o.label, 1)}, ${w.distance_m.toFixed(1)} meters`;
    });
    return sentence(`On your ${queryKind}: ${listJoin(items)}`);
  }

  if (queryKind === "closest") {
    const closest = [...objects].sort(
      (a, b) => position(a.box, frame, a.position).distance_m - position(b.box, frame, b.position).distance_m
    )[0];
    const w = position(closest.box, frame, closest.position);
    return sentence(`Closest object is ${withCount(closest.label, 1)} ${w.phrase}, at ${w.clock}`);
  }

  const hazards = ranked.filter((o) => HAZARDS.has(o.label));
  if (!hazards.length) return "No traffic or vehicle hazards detected in front of you. Path appears clear of vehicles.";
  const top = hazards.slice(0, 2).map((o) => {
    const w = position(o.box, frame, o.position);
    return `${withCount(o.label, 1)} ${w.phrase}`;
  });
  return sentence(`Hazard check: ${listJoin(top)}`);
}

/** Match a target object name for Find Object Mode. */
export function findMatchingObject(target, objects, frame) {
  if (!target || !objects?.length) return null;
  const q = target.toLowerCase().trim();
  const matches = objects.filter((o) => {
    const label = o.label.toLowerCase();
    return label === q || label.includes(q) || q.includes(label);
  });
  if (!matches.length) return null;
  return matches.sort(
    (a, b) => position(a.box, frame, a.position).distance_m - position(b.box, frame, b.position).distance_m
  )[0];
}

export function readTextNarration(result) {
  if (!result) return "Describe a scene first, then I can read its text.";
  if (!result.text?.length) return "I did not find any readable text in this scene.";
  const count = result.text.length;
  return `${count} text ${count === 1 ? "line" : "lines"}. ${result.text.map((t) => sentence(t.value)).join(" ")}`;
}
