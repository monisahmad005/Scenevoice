"use client";

import { useCallback, useState } from "react";
import SceneApp from "./SceneApp";
import WakeScreen from "./WakeScreen";

/**
 * Gates the entire SceneVoice interface behind the minimalist microphone screen.
 * Nothing else renders (and the camera stays off) until the user says "Hi Scene Voice"
 * or taps the microphone.
 */
export default function AppShell() {
  const [started, setStarted] = useState(false);
  const [initialCommand, setInitialCommand] = useState(null);

  const handleActivate = useCallback((commandAlternatives = null) => {
    setInitialCommand(commandAlternatives);
    setStarted(true);
  }, []);

  const handleSleep = useCallback(() => {
    setInitialCommand(null);
    setStarted(false);
  }, []);

  if (!started) {
    return <WakeScreen onActivate={handleActivate} />;
  }

  return <SceneApp initialCommand={initialCommand} onSleep={handleSleep} />;
}
