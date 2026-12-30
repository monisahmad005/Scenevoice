import AppShell from "./_components/AppShell";

// Root Next.js App Router entry point (Server Component).
// Delegates straight to the client-side AppShell wake gate so browser-only APIs
// (camera, SpeechRecognition, Web Audio, Canvas) stay isolated from SSR.
export default function Home() {
  return <AppShell />;
}
