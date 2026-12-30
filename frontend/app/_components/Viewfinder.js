"use client";

/**
 * Live camera viewfinder and HUD container:
 * Stacks live `<video>`, optional frozen captured `<img>`, `CgHudCanvas`, scan-sweep indicator,
 * status/activity/expression/gesture chips, camera permission/error overlays, and HUD mode switch.
 */

import { Activity, Camera, CameraOff, Hand, Layers, Loader2, RefreshCw, SwitchCamera, Video } from "lucide-react";
import CgHudCanvas from "./CgHudCanvas";
import { GhostButton, IconButton, PrimaryButton, Segmented, cx } from "./ui";

const HUD_OPTIONS = [
  { value: "all", label: "All" },
  { value: "boxes", label: "Boxes" },
  { value: "depth", label: "Depth" },
  { value: "off", label: "Off" },
];

function Corners() {
  const base = "pointer-events-none absolute h-7 w-7 border-accent";
  return (
    <>
      <span aria-hidden="true" className={cx(base, "left-3 top-3 rounded-tl-xl border-l-[3px] border-t-[3px]")} />
      <span aria-hidden="true" className={cx(base, "right-3 top-3 rounded-tr-xl border-r-[3px] border-t-[3px]")} />
      <span aria-hidden="true" className={cx(base, "bottom-3 left-3 rounded-bl-xl border-b-[3px] border-l-[3px]")} />
      <span aria-hidden="true" className={cx(base, "bottom-3 right-3 rounded-br-xl border-b-[3px] border-r-[3px]")} />
    </>
  );
}

export default function Viewfinder({
  videoRef,
  imgRef,
  camera,
  onRetryCamera,
  onSwitchCamera,
  frozen,
  onBackToLive,
  overlay,
  hudMode,
  onHudModeChange,
  highlight,
  findTarget,
  gestureState,
  gestureStatus,
  poseState,
  motionState,
  expressionState,
  activityStatus,
  touchHandlers,
  busy,
  live,
}) {
  const showVideo = !frozen;
  const displayUrl = frozen?.url ?? null;
  const cameraProblem = camera.state === "error" && !frozen;

  // Priority order for the top-left badge: captured frame > find target > live tracking > camera ready.
  const chip = (() => {
    if (frozen) return { text: "Captured frame", tone: "bg-iris text-[#0b1324]" };
    if (findTarget) return { text: `Finding: ${findTarget}`, tone: "bg-amber text-[#1f1300]", dot: true };
    if (live) return { text: "Live tracking", tone: "bg-danger text-danger-ink", dot: true };
    if (camera.state === "ready") return { text: "Camera on", tone: "bg-black/70 text-white", dot: true };
    return null;
  })();

  const activityChipText = poseState?.label
    ? `Activity: ${poseState.label}`
    : motionState?.active
      ? motionState.direction
        ? `Motion: ${motionState.direction}`
        : `Motion (${motionState.zone})`
      : activityStatus === "loading"
        ? "Loading pose…"
        : activityStatus === "ready"
          ? "Activity ready"
          : activityStatus === "error"
            ? "Pose unavailable"
            : "";

  return (
    <section aria-labelledby="viewfinder-title" className="card flex flex-col gap-3 p-3 sm:p-4">
      <h2 id="viewfinder-title" className="sr-only">
        Live camera preview and graphics overlay
      </h2>
      <div className="flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-2 rounded-xl bg-surface-2 px-3 py-1.5 text-sm font-bold text-fg">
          <Camera aria-hidden="true" className="h-4 w-4 text-accent" />
          Camera
        </span>
        {camera.state === "ready" && (
          <div className="ml-auto flex items-center gap-2">
            <IconButton icon={SwitchCamera} label="Switch between front and back camera (C)" onClick={onSwitchCamera} />
          </div>
        )}
      </div>

      <div
        className="relative aspect-[4/3] w-full touch-pan-y select-none overflow-hidden rounded-2xl bg-black sm:aspect-video"
        {...(touchHandlers || {})}
      >
        {/* Keep <video> mounted (`invisible`) under a captured <img> so MediaPipe hand gestures
            (e.g. open palm to resume live) and camera feeds keep running without restart latency. */}
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          aria-label="Live camera preview. Double-tap to describe, swipe right to read text, swipe down to stop voice."
          className={cx("absolute inset-0 h-full w-full object-contain", !showVideo && "invisible")}
        />
        {displayUrl && (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            ref={imgRef}
            src={displayUrl}
            alt="Analysed frame"
            className="absolute inset-0 h-full w-full object-contain"
          />
        )}

        <CgHudCanvas
          overlay={overlay}
          hudMode={hudMode}
          highlight={highlight}
          findTarget={findTarget}
          gestureState={gestureState}
          poseState={poseState}
          motionState={motionState}
          expressionState={expressionState}
        />
        <Corners />

        {busy && (
          <div aria-hidden="true" className="pointer-events-none absolute inset-0 overflow-hidden">
            <div className="scan-sweep absolute inset-x-0 top-0 h-1/2" />
          </div>
        )}

        <div className="pointer-events-none absolute left-4 right-4 top-4 flex flex-wrap items-center justify-between gap-2">
          {chip && (
            <span className={cx("inline-flex max-w-[60%] items-center gap-2 truncate rounded-full px-3 py-1 text-sm font-bold", chip.tone)}>
              {chip.dot && <span aria-hidden="true" className="h-2 w-2 rounded-full bg-current motion-safe:animate-pulse" />}
              {chip.text}
            </span>
          )}
          <div className="ml-auto flex flex-wrap items-center gap-1.5">
            {showVideo && (expressionState?.expression === "smiling" || expressionState?.expression === "angry") && (
              <span
                className={cx(
                  "inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold",
                  expressionState.expression === "angry" ? "bg-danger text-danger-ink" : "bg-ok text-[#04210f]"
                )}
              >
                {expressionState.label}
              </span>
            )}
            {showVideo && expressionState?.headLabel && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#56b4e9] px-3 py-1 text-xs font-bold text-[#071426]">
                {expressionState.headLabel}
              </span>
            )}
            {showVideo && activityChipText && (
              <span
                className={cx(
                  "inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold",
                  poseState?.action === "fallen" || poseState?.action === "approaching"
                    ? "bg-danger text-danger-ink"
                    : activityStatus === "error" && !poseState?.label && !motionState?.active
                      ? "bg-amber text-[#1f1300]"
                      : poseState?.label || motionState?.active
                        ? "bg-iris text-[#0b1324]"
                        : "bg-black/75 text-white"
                )}
              >
                <Activity aria-hidden="true" className="h-3.5 w-3.5" />
                {activityChipText}
              </span>
            )}
            {gestureStatus && gestureStatus !== "off" && (
              <span
                className={cx(
                  "inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold",
                  gestureStatus === "ready"
                    ? "bg-ok/90 text-[#04210f]"
                    : gestureStatus === "loading"
                      ? "bg-black/75 text-white"
                      : "bg-danger text-danger-ink"
                )}
              >
                <Hand aria-hidden="true" className="h-3.5 w-3.5" />
                {gestureStatus === "ready" ? "Gestures on" : gestureStatus === "loading" ? "Loading gestures…" : "Gesture error"}
              </span>
            )}
          </div>
        </div>

        {camera.state === "starting" && !frozen && (
          <div className="absolute inset-0 grid place-items-center text-white">
            <p className="flex items-center gap-3 rounded-2xl bg-black/60 px-5 py-3 font-semibold">
              <Loader2 aria-hidden="true" className="h-5 w-5 motion-safe:animate-spin" />
              Starting camera
            </p>
          </div>
        )}

        {camera.state === "idle" && !frozen && (
          <div className="absolute inset-0 grid place-items-center p-6 text-center text-white">
            <div className="flex max-w-sm flex-col items-center gap-4">
              <Video aria-hidden="true" className="h-10 w-10 opacity-80" />
              <p className="text-lg font-semibold">Turn on the camera to describe what is in front of you.</p>
              <PrimaryButton onClick={onRetryCamera}>
                <Camera aria-hidden="true" className="h-5 w-5" /> Turn on camera
              </PrimaryButton>
            </div>
          </div>
        )}

        {cameraProblem && (
          <div role="alert" className="absolute inset-0 grid place-items-center bg-black/80 p-6 text-center text-white">
            <div className="flex max-w-md flex-col items-center gap-4">
              <CameraOff aria-hidden="true" className="h-10 w-10 text-[#ff9aa9]" />
              <p className="text-lg font-semibold">
                {camera.error === "blocked"
                  ? "Camera access is blocked. Allow the camera in your browser's site settings, then try again."
                  : camera.error === "busy"
                    ? "Another app is using the camera. Close it, then try again."
                    : camera.error === "insecure"
                      ? "The camera needs a secure page. Open the app on localhost or over HTTPS."
                      : "No camera was found. Connect a camera and try again."}
              </p>
              <div className="flex flex-wrap justify-center gap-3">
                <PrimaryButton onClick={onRetryCamera}>
                  <RefreshCw aria-hidden="true" className="h-5 w-5" /> Try again
                </PrimaryButton>
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-2xl bg-surface-2 px-3 py-2">
        <span className="flex items-center gap-2 text-sm font-semibold text-fg-2">
          <Layers aria-hidden="true" className="h-4 w-4 text-accent" />
          HUD overlay
        </span>
        <Segmented
          label="Computer graphics overlay mode"
          value={hudMode}
          onChange={onHudModeChange}
          options={HUD_OPTIONS}
          size="sm"
          className="ml-auto min-w-[14rem] flex-1 sm:flex-none"
        />
      </div>

      {frozen && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-iris-soft px-4 py-2.5">
          <p className="text-sm font-semibold text-fg">Showing the frame that was analysed.</p>
          <GhostButton onClick={onBackToLive} className="min-h-10 px-4 text-sm">
            <Video aria-hidden="true" className="h-4 w-4" /> Back to live view
          </GhostButton>
        </div>
      )}
    </section>
  );
}
