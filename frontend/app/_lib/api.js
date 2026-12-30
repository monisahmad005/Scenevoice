// Thin client for the FastAPI backend v3.
// Supports both one-shot JSON (/analyze) and progressive NDJSON streaming (/analyze/stream).
//
// Both request() and analyzeStream() merge timeout and caller AbortSignal into one AbortController
// and tag signal.reason ("timeout" vs "cancelled") so UI distinguishes slow backend vs user cancel.
// NDJSON streams decode UTF-8 incrementally ({ stream: true }) with newline buffering across chunks,
// and gracefully fall back to POST /analyze when an older v2 backend returns HTTP 404.

export const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "/backend").replace(/\/$/, "");
export const STATS_EXPORT_URL = `${API_BASE}/stats/export`;

export class ServiceError extends Error {
  constructor(message, { offline = false, status = 0, cancelled = false } = {}) {
    super(message);
    this.offline = offline;
    this.status = status;
    this.cancelled = cancelled;
  }
}

async function request(path, { method = "GET", body, timeoutMs = 10000, signal } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort("timeout"), timeoutMs);
  const onAbort = () => controller.abort("cancelled");
  signal?.addEventListener("abort", onAbort, { once: true });
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
  } catch {
    const reason = controller.signal.reason;
    if (reason === "timeout") {
      throw new ServiceError("The scene service took too long to answer. Try again in a moment.");
    }
    if (reason === "cancelled") throw new ServiceError("Cancelled.", { cancelled: true });
    throw new ServiceError(
      "I cannot reach the SceneVoice service. Make sure the backend is running on port 8000.",
      { offline: true }
    );
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
  if (!response.ok) {
    let detail = null;
    try {
      const data = await response.json();
      if (typeof data.detail === "string") detail = data.detail;
    } catch {
      // not a FastAPI error body
    }
    if (!detail && response.status >= 500) {
      throw new ServiceError(
        "I cannot reach the SceneVoice service. Make sure the backend is running on port 8000.",
        { offline: true, status: response.status }
      );
    }
    throw new ServiceError(detail || `The scene service returned an error (${response.status}).`, { status: response.status });
  }
  return response.json();
}

export function analyze({ image, tasks, live = false, question, bypassCache = false, signal, timeoutMs = 90000 }) {
  return request("/analyze", {
    method: "POST",
    body: { image, tasks, live, question: question || undefined, bypass_cache: bypassCache },
    timeoutMs,
    signal,
  });
}

/**
 * Progressive NDJSON stream consumer. Calls onEvent(payload) for each stage:
 *   meta -> objects (with depth_grid) -> text -> final
 */
export async function analyzeStream({ image, tasks, live = false, question, bypassCache = false, signal, timeoutMs = 90000, onEvent }) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort("timeout"), timeoutMs);
  const onAbort = () => controller.abort("cancelled");
  signal?.addEventListener("abort", onAbort, { once: true });

  let response;
  try {
    response = await fetch(`${API_BASE}/analyze/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image, tasks, live, question: question || undefined, bypass_cache: bypassCache }),
      signal: controller.signal,
    });
  } catch {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
    if (controller.signal.reason === "cancelled") throw new ServiceError("Cancelled.", { cancelled: true });
    if (controller.signal.reason === "timeout") throw new ServiceError("The scene service took too long to answer.");
    throw new ServiceError(
      "I cannot reach the SceneVoice service. Make sure the backend is running on port 8000.",
      { offline: true }
    );
  }

  if (!response.ok || !response.body) {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
    // Gracefully fall back to /analyze if running against an older v2 backend
    if (response.status === 404) {
      const data = await analyze({ image, tasks, live, question, bypassCache, signal, timeoutMs });
      onEvent?.({ event: "final", ...data });
      return data;
    }
    throw new ServiceError(
      "I cannot reach the SceneVoice service. Make sure the backend is running on port 8000.",
      { offline: response.status >= 500, status: response.status }
    );
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalData = null;

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const payload = JSON.parse(trimmed);
        if (payload.event === "error") {
          throw new ServiceError(payload.detail || "Analysis failed.", { status: payload.status || 500 });
        }
        onEvent?.(payload);
        if (payload.event === "final") finalData = payload;
      }
    }
    if (buffer.trim()) {
      const payload = JSON.parse(buffer.trim());
      if (payload.event === "error") throw new ServiceError(payload.detail || "Analysis failed.");
      onEvent?.(payload);
      if (payload.event === "final") finalData = payload;
    }
  } catch (err) {
    if (err instanceof ServiceError) throw err;
    if (controller.signal.reason === "cancelled") throw new ServiceError("Cancelled.", { cancelled: true });
    if (controller.signal.reason === "timeout") throw new ServiceError("The scene service took too long to answer.");
    throw new ServiceError("The live stream was interrupted. Try again in a moment.");
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }

  if (!finalData) throw new ServiceError("No analysis result was returned.");
  return finalData;
}

export function resetTracker() {
  return request("/tracker/reset", { method: "POST", timeoutMs: 4000 }).catch(() => null);
}

export function fetchHealth() {
  return request("/health", { timeoutMs: 4000 });
}

export function sendFeedback(scanId, helpful) {
  return request("/feedback", { method: "POST", body: { scan_id: scanId, helpful }, timeoutMs: 5000 });
}

export function fetchStats() {
  return request("/stats", { timeoutMs: 5000 });
}
