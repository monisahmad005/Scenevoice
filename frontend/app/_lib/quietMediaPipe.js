"use client";

// MediaPipe/TFLite WASM writes harmless startup messages (like
// "INFO: Created TensorFlow Lite XNNPACK delegate for CPU.") to stderr,
// which Emscripten routes to console.error — causing Next.js dev mode to show
// a false red "Console Error" overlay. This ref-counted helper suppresses ONLY
// those known MediaPipe INFO/WARNING lines while letting real errors through.
//
// Also owns the shared @mediapipe/tasks-vision loader: ref-counting (`depth`) keeps console.error
// wrapped across overlapping sync/async calls, runMediaPipeInit() serializes createFromOptions()
// to avoid the v1.5.0 self.ModuleFactory race, and loadVisionTask() probes local /models/*.task
// via HEAD before falling back across CDN URLs and GPU -> CPU delegates.

const NOISE_RE = /^(?:INFO|WARNING):\s*(?:Created TensorFlow Lite|XNNPACK|GL version|All log messages|W0000|I0000)|inference_feedback_manager|feedback manager requires/i;

let origConsoleError = null;
let depth = 0;

function filteredConsoleError(...args) {
  const first = typeof args[0] === "string" ? args[0] : "";
  if (NOISE_RE.test(first)) return;
  return origConsoleError?.apply(console, args);
}

export function withQuietMediaPipeSync(fn) {
  if (typeof window === "undefined") return fn();
  if (depth === 0) {
    origConsoleError = console.error;
    console.error = filteredConsoleError;
  }
  depth += 1;
  try {
    return fn();
  } finally {
    depth -= 1;
    if (depth === 0 && origConsoleError) {
      console.error = origConsoleError;
      origConsoleError = null;
    }
  }
}

export async function withQuietMediaPipeAsync(fn) {
  if (typeof window === "undefined") return fn();
  if (depth === 0) {
    origConsoleError = console.error;
    console.error = filteredConsoleError;
  }
  depth += 1;
  try {
    return await fn();
  } finally {
    depth -= 1;
    if (depth === 0 && origConsoleError) {
      console.error = origConsoleError;
      origConsoleError = null;
    }
  }
}

export const MEDIAPIPE_WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";

let initChain = Promise.resolve();
let visionPromise = null;
let filesetPromise = null;

/**
 * Strictly serialize MediaPipe Tasks Vision initialization calls.
 * @mediapipe/tasks-vision v1.5.0 reads and clears global self.ModuleFactory and
 * self.Module inside createFromOptions(); concurrent calls from PoseLandmarker,
 * FaceLandmarker, and GestureRecognizer race and can silently drop trackers.
 */
export function runMediaPipeInit(fn) {
  const next = initChain.then(fn, fn);
  // Keep initChain fulfilled even if `fn` rejects so one failed model never stalls later trackers.
  initChain = next.then(
    () => undefined,
    () => undefined
  );
  return next;
}

export async function getMediaPipeVision() {
  if (!visionPromise) {
    visionPromise = import("@mediapipe/tasks-vision").catch((err) => {
      visionPromise = null;
      throw err;
    });
  }
  return visionPromise;
}

export async function getVisionFileset(wasmUrl = MEDIAPIPE_WASM_URL) {
  if (!filesetPromise) {
    filesetPromise = getMediaPipeVision()
      .then((vision) => vision.FilesetResolver.forVisionTasks(wasmUrl))
      .catch((err) => {
        filesetPromise = null;
        throw err;
      });
  }
  return filesetPromise;
}

/**
 * Shared loader for PoseLandmarker, FaceLandmarker, and GestureRecognizer.
 * Reuses one FilesetResolver, probes local /models/*.task paths to skip missing
 * files without booting WASM, and serializes createFromOptions() calls.
 */
export async function loadVisionTask({ modelUrls, create, wasmUrl = MEDIAPIPE_WASM_URL }) {
  const vision = await getMediaPipeVision();
  const fileset = await getVisionFileset(wasmUrl);
  let lastError = null;
  for (const modelAssetPath of modelUrls) {
    if (modelAssetPath.startsWith("/") && typeof fetch === "function") {
      try {
        // Probe local /models/*.task first so missing local assets fall back to CDN without booting WASM.
        const probe = await fetch(modelAssetPath, { method: "HEAD" });
        if (probe.status === 404) continue;
      } catch {
        // Proceed if HEAD is blocked or offline.
      }
    }
    for (const delegate of ["GPU", "CPU"]) {
      try {
        return await runMediaPipeInit(() =>
          withQuietMediaPipeAsync(() => create(vision, fileset, { modelAssetPath, delegate }))
        );
      } catch (err) {
        lastError = err;
        const msg = String(err?.message || "");
        // Missing asset (404) won't succeed on CPU either — jump straight to the next URL.
        if (/Failed to fetch model|\(404\)|404/i.test(msg)) break;
      }
    }
  }
  throw lastError || new Error("Could not load MediaPipe vision task.");
}

