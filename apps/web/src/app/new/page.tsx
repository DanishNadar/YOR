"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { reconstructionModes, resumableUpload, unwrap, type Observation, type Schemas } from "@yor/shared";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState, type DragEvent } from "react";
import { CameraCapture } from "@/components/camera-capture";
import { PageHeader } from "@/components/shell";
import { api, apiBaseUrl, formatBytes, tokenStore } from "@/lib/api";

type Mode = Schemas["ReconstructionCreate"]["mode"];
type Profile = Schemas["ReconstructionCreate"]["profile"];
type Objective = Schemas["ReconstructionCreate"]["objective"];

interface QueuedFile {
  file: File;
  sentBytes: number;
  status: "queued" | "uploading" | "done" | "failed";
  uploadId?: string;
  error?: string;
  observation?: Observation;
}

interface Recommendation {
  mode: string;
  model: string | null;
  reasons: string[];
  alternatives: { mode: string }[];
  blocked: { mode: string; reasons: string[] }[];
}

const acceptedTypes = ["image/jpeg", "image/png", "image/webp", "image/heic", "video/mp4", "video/quicktime", "video/webm", "video/x-matroska"];
const subjectTypes = ["object", "face", "person", "scene", "dynamic"] as const;
const samplingChoices = [
  { label: "Native frames", strategy: "native", intervalMs: 0 },
  { label: "33.3 ms", strategy: "interval", intervalMs: 33.333 },
  { label: "50 ms (default)", strategy: "interval", intervalMs: 50 },
  { label: "100 ms", strategy: "interval", intervalMs: 100 },
  { label: "200 ms", strategy: "interval", intervalMs: 200 },
  { label: "Adaptive", strategy: "adaptive", intervalMs: 50 },
  { label: "Custom", strategy: "interval", intervalMs: -1 },
];

function contentTypeOf(file: File): string {
  if (file.type) return file.type.split(";")[0];
  const extension = file.name.split(".").pop()?.toLowerCase();
  return { jpg: "image/jpeg", jpeg: "image/jpeg", png: "image/png", webp: "image/webp", heic: "image/heic", mp4: "video/mp4", mov: "video/quicktime", webm: "video/webm", mkv: "video/x-matroska" }[extension ?? ""] ?? "application/octet-stream";
}

function captureKind(files: File[]): "images" | "video" | "mixed" {
  const videos = files.filter((file) => contentTypeOf(file).startsWith("video/")).length;
  return videos === 0 ? "images" : videos === files.length ? "video" : "mixed";
}

function NewReconstruction() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const [projectId, setProjectId] = useState(searchParams.get("project") ?? "");
  const [projectName, setProjectName] = useState("");
  const [subjectType, setSubjectType] = useState<(typeof subjectTypes)[number]>("object");
  const [captureId, setCaptureId] = useState<string | null>(null);
  const [queue, setQueue] = useState<QueuedFile[]>([]);
  const [mode, setMode] = useState<Mode>("auto");
  const [profile, setProfile] = useState<Profile>("balanced");
  const [objective, setObjective] = useState<Objective>("visual");
  const [sampling, setSampling] = useState(2);
  const [customInterval, setCustomInterval] = useState(75);
  const [markerSizeMm, setMarkerSizeMm] = useState("");
  const [recommendation, setRecommendation] = useState<Recommendation | null>(null);
  const [error, setError] = useState<string | null>(null);

  const projects = useQuery({ queryKey: ["projects"], queryFn: async () => unwrap(await api.GET("/projects")) });
  const profiles = useQuery({ queryKey: ["profiles"], queryFn: async () => unwrap(await api.GET("/profiles")) as { profiles: Record<string, unknown>; objectives: Record<string, unknown> } });

  function addFiles(files: Iterable<File>) {
    const accepted = [...files].filter((file) => acceptedTypes.includes(contentTypeOf(file)));
    setQueue((current) => [...current, ...accepted.map((file) => ({ file, sentBytes: 0, status: "queued" as const }))]);
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    addFiles(event.dataTransfer.files);
  }

  async function ensureCapture(): Promise<{ project: string; capture: string }> {
    let project = projectId;
    if (!project) {
      const created = unwrap(await api.POST("/projects", { body: { name: projectName || `Reconstruction ${new Date().toLocaleString()}`, subjectType, description: null } }));
      project = created.id;
      setProjectId(project);
    }
    let capture = captureId;
    if (!capture) {
      const session = unwrap(await api.POST("/projects/{projectId}/captures", { params: { path: { projectId: project } }, body: { kind: captureKind(queue.map((item) => item.file)), device: { userAgent: navigator.userAgent }, notes: null } }));
      capture = session.id;
      setCaptureId(capture);
    }
    return { project, capture };
  }

  // Uploads sequentially; failed items keep their uploadId so a retry resumes from the parts the server already holds
  const upload = useMutation({
    mutationFn: async () => {
      setError(null);
      const { project, capture } = await ensureCapture();
      for (let index = 0; index < queue.length; index++) {
        const item = queue[index];
        if (item.status === "done") continue;
        const update = (patch: Partial<QueuedFile>) => setQueue((current) => current.map((entry, i) => (i === index ? { ...entry, ...patch } : entry)));
        update({ status: "uploading", error: undefined });
        try {
          const observation = await resumableUpload({
            client: api,
            baseUrl: apiBaseUrl,
            accessToken: () => tokenStore.getAccessToken(),
            captureSessionId: capture,
            filename: item.file.name,
            contentType: contentTypeOf(item.file),
            totalBytes: item.file.size,
            readChunk: async (start, end) => item.file.slice(start, end),
            existingUploadId: item.uploadId,
            sensorMetadata: { lastModified: item.file.lastModified, source: "web" },
            onProgress: (progress) => update({ sentBytes: progress.sentBytes, uploadId: progress.uploadId }),
          });
          update({ status: "done", sentBytes: item.file.size, observation: observation as Observation });
        } catch (caught) {
          update({ status: "failed", error: (caught as Error).message });
        }
      }
      const plan = await api.POST("/projects/{projectId}/plan", { params: { path: { projectId: project } }, body: { captureSessionIds: [capture], objective } });
      setRecommendation(unwrap(plan) as unknown as Recommendation);
    },
    onError: (caught) => setError((caught as Error).message),
  });

  const launch = useMutation({
    mutationFn: async () => {
      if (!projectId || !captureId) throw new Error("upload observations first");
      const choice = samplingChoices[sampling];
      const options: Record<string, unknown> = {
        video: { strategy: choice.strategy, intervalMs: choice.intervalMs < 0 ? customInterval : choice.intervalMs },
      };
      if (markerSizeMm) options.fiducials = { enabled: true, markerSizeMm: Number(markerSizeMm) };
      const job = unwrap(
        await api.POST("/projects/{projectId}/reconstructions", {
          params: { path: { projectId } },
          body: { mode, profile, objective, captureSessionIds: [captureId], observationIds: null, options, idempotencyKey: `${captureId}-${mode}-${profile}-${objective}-${Date.now()}` },
        }),
      );
      router.push(`/studio/${job.id}`);
    },
    onError: (caught) => setError((caught as Error).message),
  });

  const uploadedCount = queue.filter((item) => item.status === "done").length;
  const totalBytes = queue.reduce((sum, item) => sum + item.file.size, 0);
  const sentBytes = queue.reduce((sum, item) => sum + item.sentBytes, 0);
  const hasVideo = queue.some((item) => contentTypeOf(item.file).startsWith("video/"));

  return (
    <div>
      <PageHeader title="New Reconstruction" subtitle="Upload images or video, review the recommended pipeline, then launch" />
      <div className="grid grid-cols-1 gap-4 p-6 xl:grid-cols-3">
        <div className="flex flex-col gap-4 xl:col-span-2">
          <div className="panel">
            <div className="panel-header">1 · Project</div>
            <div className="grid grid-cols-2 gap-3 p-3">
              <div>
                <label className="muted mb-1 block text-[12px]">Existing project</label>
                <select className="input" value={projectId} onChange={(e) => { setProjectId(e.target.value); setCaptureId(null); }} disabled={!!captureId}>
                  <option value="">Create a new project</option>
                  {projects.data?.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
                </select>
              </div>
              {!projectId && (
                <>
                  <div>
                    <label className="muted mb-1 block text-[12px]">New project name</label>
                    <input className="input" value={projectName} onChange={(e) => setProjectName(e.target.value)} placeholder="Untitled" />
                  </div>
                  <div>
                    <label className="muted mb-1 block text-[12px]">Subject</label>
                    <select className="input" value={subjectType} onChange={(e) => setSubjectType(e.target.value as (typeof subjectTypes)[number])}>
                      {subjectTypes.map((type) => <option key={type}>{type}</option>)}
                    </select>
                  </div>
                </>
              )}
            </div>
          </div>

          <div className="panel" onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
            <div className="panel-header">
              <span>2 · Observations</span>
              <span>{queue.length} files · {formatBytes(totalBytes)} · no count limit</span>
            </div>
            <label className="m-3 flex cursor-pointer flex-col items-center justify-center rounded border border-dashed py-8 text-[13px]" style={{ borderColor: "var(--border)" }}>
              <span>Drop images or videos here, or click to choose</span>
              <span className="muted text-[11px]">JPEG · PNG · WebP · HEIC · MP4 · MOV · WebM · MKV — originals are preserved unmodified</span>
              <input type="file" multiple accept={acceptedTypes.join(",")} className="hidden" onChange={(e) => e.target.files && addFiles(e.target.files)} />
            </label>
            {queue.length > 0 && (
              <div className="max-h-72 overflow-auto px-3 pb-3">
                <table className="w-full text-[12px]">
                  <tbody>
                    {queue.map((item, index) => (
                      <tr key={`${item.file.name}-${index}`} className="border-t" style={{ borderColor: "var(--border)" }}>
                        <td className="mono py-1 pr-2">{item.file.name}</td>
                        <td className="muted pr-2">{formatBytes(item.file.size)}</td>
                        <td className="w-40 pr-2">
                          <div className="h-1.5 rounded" style={{ background: "var(--surface-3)" }}>
                            <div className="h-1.5 rounded" style={{ width: `${(100 * item.sentBytes) / item.file.size}%`, background: item.status === "failed" ? "var(--color-danger)" : "var(--color-accent)" }} />
                          </div>
                        </td>
                        <td className="w-20" title={item.error}>
                          <span style={{ color: item.status === "failed" ? "var(--color-danger)" : undefined }}>{item.status}</span>
                        </td>
                        <td className="w-6 text-right">
                          {item.status !== "done" && item.status !== "uploading" && (
                            <button className="muted" onClick={() => setQueue((current) => current.filter((_, i) => i !== index))}>×</button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <div className="flex items-center gap-3 border-t px-3 py-2" style={{ borderColor: "var(--border)" }}>
              <button className="btn btn-primary" disabled={!queue.some((i) => i.status !== "done") || upload.isPending} onClick={() => upload.mutate()}>
                {upload.isPending ? `Uploading ${formatBytes(sentBytes)} / ${formatBytes(totalBytes)}` : queue.some((i) => i.status === "failed") ? "Resume upload" : "Upload"}
              </button>
              <span className="muted text-[12px]">{uploadedCount} of {queue.length} stored</span>
            </div>
          </div>

          <CameraCapture onCapture={(file) => addFiles([file])} />
        </div>

        <div className="flex flex-col gap-4">
          <div className="panel">
            <div className="panel-header">3 · Recommended pipeline</div>
            <div className="p-3 text-[13px]">
              {!recommendation && <p className="muted">Upload observations to get a recommendation based on their content.</p>}
              {recommendation && (
                <>
                  <div className="mb-2">
                    <span className="tag">{recommendation.mode}</span> {recommendation.model && <span className="muted mono text-[11px]">via {recommendation.model}</span>}
                  </div>
                  <ul className="muted mb-2 list-disc pl-4 text-[12px]">
                    {recommendation.reasons.map((reason) => <li key={reason}>{reason}</li>)}
                  </ul>
                  {recommendation.blocked.length > 0 && (
                    <div className="text-[12px]" style={{ color: "var(--color-amber)" }}>
                      Unavailable here: {recommendation.blocked.map((b) => `${b.mode} (${b.reasons.join("; ")})`).join(", ")}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">4 · Configuration</div>
            <div className="flex flex-col gap-3 p-3">
              <div>
                <label className="muted mb-1 block text-[12px]">Mode {recommendation && mode === "auto" && <span>(automatic → {recommendation.mode})</span>}</label>
                <select className="input" value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
                  {reconstructionModes.filter((m) => m.id !== "progressive").map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                </select>
                <p className="muted mt-1 text-[11px]">{reconstructionModes.find((m) => m.id === mode)?.description}</p>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="muted mb-1 block text-[12px]">Profile</label>
                  <select className="input" value={profile} onChange={(e) => setProfile(e.target.value as Profile)}>
                    {Object.keys(profiles.data?.profiles ?? { balanced: 1 }).map((name) => <option key={name}>{name}</option>)}
                  </select>
                </div>
                <div>
                  <label className="muted mb-1 block text-[12px]">Objective</label>
                  <select className="input" value={objective} onChange={(e) => setObjective(e.target.value as Objective)}>
                    {Object.keys(profiles.data?.objectives ?? { visual: 1 }).map((name) => <option key={name}>{name}</option>)}
                  </select>
                </div>
              </div>
              {hasVideo && (
                <div>
                  <label className="muted mb-1 block text-[12px]">Video frame sampling</label>
                  <select className="input" value={sampling} onChange={(e) => setSampling(Number(e.target.value))}>
                    {samplingChoices.map((choice, index) => <option key={choice.label} value={index}>{choice.label}</option>)}
                  </select>
                  {samplingChoices[sampling].intervalMs < 0 && (
                    <input className="input mt-2" type="number" min={1} step={0.1} value={customInterval} onChange={(e) => setCustomInterval(Number(e.target.value))} />
                  )}
                  <p className="muted mt-1 text-[11px]">Sampling follows presentation timestamps; intervals shorter than the frame period never duplicate frames.</p>
                </div>
              )}
              <div>
                <label className="muted mb-1 block text-[12px]">AprilTag marker size (mm, optional)</label>
                <input className="input" type="number" min={1} step={0.1} value={markerSizeMm} onChange={(e) => setMarkerSizeMm(e.target.value)} placeholder="enables metric scale" />
              </div>
              <button className="btn btn-primary justify-center" disabled={!uploadedCount || launch.isPending || upload.isPending} onClick={() => launch.mutate()}>
                {launch.isPending ? "Launching…" : "Launch reconstruction"}
              </button>
              {error && <div className="text-[12px]" style={{ color: "var(--color-danger)" }}>{error}</div>}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function NewReconstructionPage() {
  return (
    <Suspense>
      <NewReconstruction />
    </Suspense>
  );
}
