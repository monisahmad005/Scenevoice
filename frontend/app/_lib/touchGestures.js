"use client";

import { useRef } from "react";

/**
 * Eyes-free surface gestures for phones, tablets, and trackpads on the viewfinder:
 *   - Double tap       -> describe scene
 *   - Long press       -> voice command
 *   - Swipe right      -> read text
 *   - Swipe left       -> repeat last message
 *   - Swipe up         -> toggle live mode
 *   - Swipe down       -> stop voice immediately
 */
// Uses Pointer Events for unified touch/mouse/trackpad handling, ignoring secondary clicks and
// interactive descendants (button/a/input/select). Thresholds: long press 650 ms (canceled if moved
// > 16 px), swipe >= 65 px along dominant axis within 600 ms (clears lastTap), double tap within 360 ms.
export function useTouchGestures({ enabled, onDescribe, onReadText, onRepeat, onStop, onToggleLive, onVoice }) {
  const stateRef = useRef({ x: 0, y: 0, t: 0, lastTap: 0, timer: null, moved: false });

  if (!enabled) return {};

  const clearLong = () => {
    if (stateRef.current.timer) {
      clearTimeout(stateRef.current.timer);
      stateRef.current.timer = null;
    }
  };

  return {
    onPointerDown: (event) => {
      if (event.button > 0 || event.target.closest("button, a, input, select")) return;
      const now = performance.now();
      stateRef.current.x = event.clientX;
      stateRef.current.y = event.clientY;
      stateRef.current.t = now;
      stateRef.current.moved = false;
      clearLong();
      stateRef.current.timer = setTimeout(() => {
        if (!stateRef.current.moved) {
          stateRef.current.moved = true;
          onVoice?.();
        }
      }, 650);
    },
    onPointerMove: (event) => {
      const dx = event.clientX - stateRef.current.x;
      const dy = event.clientY - stateRef.current.y;
      if (Math.hypot(dx, dy) > 16) {
        stateRef.current.moved = true;
        clearLong();
      }
    },
    onPointerUp: (event) => {
      if (event.target.closest("button, a, input, select")) return;
      clearLong();
      const now = performance.now();
      const dx = event.clientX - stateRef.current.x;
      const dy = event.clientY - stateRef.current.y;
      const dt = now - stateRef.current.t;

      // Directional swipe
      if (dt < 600 && Math.max(Math.abs(dx), Math.abs(dy)) >= 65) {
        if (Math.abs(dx) > Math.abs(dy)) {
          if (dx > 0) onReadText?.();
          else onRepeat?.();
        } else if (dy < 0) {
          onToggleLive?.();
        } else {
          onStop?.();
        }
        stateRef.current.lastTap = 0;
        return;
      }

      // Double tap
      if (!stateRef.current.moved && dt < 320) {
        if (now - stateRef.current.lastTap < 360) {
          stateRef.current.lastTap = 0;
          onDescribe?.();
        } else {
          stateRef.current.lastTap = now;
        }
      }
    },
    onPointerCancel: clearLong,
  };
}
