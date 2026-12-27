"use client";

// MediaPipe/TFLite WASM writes harmless startup messages (like
// "INFO: Created TensorFlow Lite XNNPACK delegate for CPU.") to stderr,
// which Emscripten routes to console.error — causing Next.js dev mode to show
// a false red "Console Error" overlay. This ref-counted helper suppresses ONLY
// those known MediaPipe INFO/WARNING lines while letting real errors through.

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
