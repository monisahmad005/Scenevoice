// Pure JS arbitration rules preventing background camera announcements from
// drowning out the microphone while the user wakes SceneVoice or speaks a command.
//
// shouldSpeakAmbient() priority order: busy (suppresses even critical during capture)
//   > critical (breaks through voicePriority/speaking/gap) > voicePriority (quiet window while
//   awake/listening for a command) > active speech (unless allowQueue) > 2.2 s ambient cooldown gap.
// isBargeInCommand() stays <= 4 words and rejects "stop sign" to avoid TTS self-interruption.

export const AMBIENT_SPEECH_GAP_MS = 2200;

/**
 * Decide whether an unsolicited camera event (pose, motion, expression, head move,
 * or non-urgent live object update) should speak right now.
 * User-initiated replies (describe, read text, volume, queries, etc.) bypass this gate.
 */
export function shouldSpeakAmbient({
  voicePriority = false,
  busy = false,
  speaking = false,
  critical = false,
  allowQueue = false,
  now = 0,
  lastAmbientAt = 0,
  minGapMs = AMBIENT_SPEECH_GAP_MS,
}) {
  if (busy) return false;
  if (critical) return true;
  if (voicePriority) return false;
  if (speaking && !allowQueue) return false;
  if (!allowQueue && now - lastAmbientAt < minGapMs) return false;
  return true;
}

/**
 * True for short urgent barge-in commands allowed while TTS is active or just ended,
 * guarding against self-triggering from spoken text such as "stop sign".
 */
export function isBargeInCommand(transcript) {
  const norm = String(transcript || "")
    .toLowerCase()
    .replace(/[“”"'.,!?;:()[\]{}]/g, " ")
    .replace(/\bshut\s+town\b|\bshot\s+down\b|\bshat\s+down\b/g, "shut down")
    .replace(/\s+/g, " ")
    .trim();
  if (!norm) return false;
  if (/\bstop\s+sign\b/.test(norm)) return false;
  const wordCount = norm.split(" ").length;
  if (wordCount > 4) return false;
  return /\b(stop|quiet|silence|pause|mute|shut\s*down)\b/.test(norm);
}
