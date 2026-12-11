"use client";

import { useEffect, useRef, useState } from "react";

// Browser camera: still photos via canvas, video via MediaRecorder; captured files join the upload queue
export function CameraCapture({ onCapture }: { onCapture: (file: File) => void }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [recording, setRecording] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [captured, setCaptured] = useState(0);

  useEffect(() => () => stream?.getTracks().forEach((track) => track.stop()), [stream]);

  async function start() {
    setError(null);
    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: "environment" }, audio: false });
      setStream(media);
      if (videoRef.current) videoRef.current.srcObject = media;
    } catch (caught) {
      setError(`Camera unavailable: ${(caught as Error).message}`);
    }
  }

  function stop() {
    stream?.getTracks().forEach((track) => track.stop());
    setStream(null);
  }

  function photo() {
    const video = videoRef.current;
    if (!video || !video.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d")!.drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      onCapture(new File([blob], `camera_${Date.now()}.jpg`, { type: "image/jpeg" }));
      setCaptured((count) => count + 1);
    }, "image/jpeg", 0.95);
  }

  function toggleRecording() {
    if (!stream) return;
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      return;
    }
    const mimeType = ["video/webm;codecs=vp9", "video/webm", "video/mp4"].find((type) => MediaRecorder.isTypeSupported(type));
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType, videoBitsPerSecond: 12_000_000 } : undefined);
    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => event.data.size && chunks.push(event.data);
    recorder.onstop = () => {
      const type = (recorder.mimeType || "video/webm").split(";")[0];
      onCapture(new File(chunks, `camera_${Date.now()}.${type === "video/mp4" ? "mp4" : "webm"}`, { type }));
      setCaptured((count) => count + 1);
    };
    recorder.start(1000);
    recorderRef.current = recorder;
    setRecording(true);
  }

  return (
    <div className="panel">
      <div className="panel-header">
        <span>Browser camera</span>
        <span>{captured} captured</span>
      </div>
      <div className="p-3">
        <video ref={videoRef} autoPlay playsInline muted className="mb-3 aspect-video w-full rounded bg-black" style={{ display: stream ? "block" : "none" }} />
        {error && <div className="mb-2 text-[12px]" style={{ color: "var(--color-danger)" }}>{error}</div>}
        <div className="flex flex-wrap gap-2">
          {!stream ? (
            <button className="btn" onClick={start}>Open camera</button>
          ) : (
            <>
              <button className="btn" onClick={photo} disabled={recording}>Capture photo</button>
              <button className="btn" onClick={toggleRecording} style={recording ? { borderColor: "var(--color-danger)", color: "var(--color-danger)" } : undefined}>
                {recording ? "Stop recording" : "Record video"}
              </button>
              <button className="btn" onClick={stop} disabled={recording}>Close</button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
