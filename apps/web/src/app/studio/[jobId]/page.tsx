"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { provenanceClasses, streamJobEvents, unwrap, type Artifact, type Job, type JobEvent, type Schemas } from "@yor/shared";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { StatusTag } from "@/components/shell";
import { AnomalyTimeline, type FrameScore } from "@/components/studio/timeline";
import type { CameraMarker, ColorMode, MeshInfo, ViewOrientation } from "@/components/studio/viewer";
import { api, apiBaseUrl, fetchJobJson, formatBytes, formatSeconds, tokenStore } from "@/lib/api";

const Viewer = dynamic(() => import("@/components/studio/viewer").then((m) => m.Viewer), { ssr: false });

interface CameraRecord {
  rotation: number[][];
  center: [number, number, number];
  meanReprojectionErrorPx: number;
  observations: number;
}

interface PrintReport {
  printReady?: boolean;
  issues: string[];
  watertight: boolean;
  volume: number | null;
  boundingBox: number[];
  units: string;
  metricCalibrated: boolean;
}

// Sidecars written before orientation was exported: TripoSR objects are z-up facing +x, camera and SfM frames are OpenCV y-down
function viewFor(sidecar: MeshSidecar | undefined): ViewOrientation | null {
  if (!sidecar) return null;
  if (sidecar.view) return sidecar.view;
  if (sidecar.metadata?.inputCameraPosition) return { rotation: [[0, 1, 0], [0, 0, 1], [1, 0, 0]], origin: sidecar.metadata.inputCameraPosition };
  if (sidecar.coordinateFrame === "camera-opencv" || sidecar.coordinateFrame === "sfm") return { rotation: [[1, 0, 0], [0, -1, 0], [0, 0, -1]], origin: sidecar.coordinateFrame === "camera-opencv" ? [0, 0, 0] : null };
  return null;
}

interface MeshSidecar {
  units: string;
  metricCalibrated: boolean;
  scaleSource: string | null;
  provenance: Record<string, number>;
  metadata: { cameraScale?: number; inputCameraPosition?: number[]; texture?: { size: number; photoTexelFraction: number } };
  coordinateFrame?: string;
  view?: ViewOrientation | null;
}

type ExportFormat = Schemas["ExportRequest"]["format"];

const terminalStatuses = ["completed", "failed", "cancelled"];

function useJobJson<T>(jobId: string, artifacts: Artifact[] | undefined, path: string) {
  const exists = artifacts?.some((artifact) => artifact.relativePath === path) ?? false;
  return useQuery({ queryKey: ["job-json", jobId, path], enabled: exists, staleTime: Infinity, queryFn: () => fetchJobJson<T>(jobId, path) });
}

function Toggle({ label, value, onChange, disabled }: { label: string; value: boolean; onChange: (v: boolean) => void; disabled?: boolean }) {
  return (
    <label className={`flex items-center gap-1.5 text-[12px] ${disabled ? "opacity-40" : ""}`}>
      <input type="checkbox" checked={value} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

export default function StudioPage() {
  const { jobId } = useParams<{ jobId: string }>();
  const queryClient = useQueryClient();
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [variant, setVariant] = useState<string | null>(null);
  const [colorMode, setColorMode] = useState<ColorMode>("vertex");
  const [wireframe, setWireframe] = useState(false);
  const [showPoints, setShowPoints] = useState(false);
  const [showNormals, setShowNormals] = useState(false);
  const [showBounds, setShowBounds] = useState(false);
  const [showCameras, setShowCameras] = useState(true);
  const [measuring, setMeasuring] = useState(false);
  const [measured, setMeasured] = useState<number | null>(null);
  const [meshInfo, setMeshInfo] = useState<MeshInfo | null>(null);
  const [activeFrame, setActiveFrame] = useState<string | null>(null);
  const [compareJob, setCompareJob] = useState("");
  const [dynamicFrame, setDynamicFrame] = useState(0);
  const [tab, setTab] = useState<"stages" | "anomalies" | "metrics" | "export" | "artifacts">("stages");

  const job = useQuery({
    queryKey: ["job", jobId],
    queryFn: async () => unwrap(await api.GET("/reconstructions/{jobId}", { params: { path: { jobId } } })) as Job,
    refetchInterval: (query) => (query.state.data && terminalStatuses.includes(query.state.data.status) ? false : 3000),
  });
  const finished = !!job.data && terminalStatuses.includes(job.data.status);
  const artifacts = useQuery({
    queryKey: ["artifacts", jobId, job.data?.status, job.data?.currentStage],
    queryFn: async () => unwrap(await api.GET("/reconstructions/{jobId}/artifacts", { params: { path: { jobId }, query: {} } })),
  });
  const metrics = useQuery({ queryKey: ["metrics", jobId, job.data?.status], enabled: finished, queryFn: async () => unwrap(await api.GET("/reconstructions/{jobId}/metrics", { params: { path: { jobId } } })) });
  const projectJobs = useQuery({
    queryKey: ["jobs", job.data?.projectId],
    enabled: !!job.data,
    queryFn: async () => unwrap(await api.GET("/projects/{projectId}/reconstructions", { params: { path: { projectId: job.data!.projectId } } })),
  });

  // Live log via SSE; the server replays events after the last id so reconnects lose nothing
  useEffect(() => {
    const controller = new AbortController();
    let lastId = 0;
    const token = tokenStore.getAccessToken();
    if (!token) return;
    streamJobEvents(
      apiBaseUrl,
      jobId,
      token,
      (event) => {
        lastId = event.id;
        setEvents((current) => (current.some((e) => e.id === event.id) ? current : [...current.slice(-400), event]));
        if (event.type === "stage" || event.type === "status") queryClient.invalidateQueries({ queryKey: ["job", jobId] });
      },
      controller.signal,
      lastId,
    ).catch(() => {});
    return () => controller.abort();
  }, [jobId, queryClient]);

  const artifactList = artifacts.data ?? [];
  const meshArtifacts = artifactList.filter((a) => a.kind === "mesh" && (a.meta as { format?: string }).format === "glb");
  const variants = [...new Set(meshArtifacts.map((a) => (a.meta as { variant: string }).variant))];
  const activeVariant = variant && variants.includes(variant) ? variant : (variants.find((v) => !v.includes("measured")) ?? variants[0] ?? null);
  const meshUrl = meshArtifacts.find((a) => (a.meta as { variant: string }).variant === activeVariant)?.url ?? null;
  const dynamicFrames = artifactList.filter((a) => a.kind === "pointcloud" && /frame_\d+\.ply$/.test(a.relativePath)).sort((a, b) => a.relativePath.localeCompare(b.relativePath));
  const fallbackCloud = artifactList.find((a) => a.kind === "pointcloud" && !/frame_\d+/.test(a.relativePath))?.url ?? null;
  const pointCloudUrl = dynamicFrames.length ? dynamicFrames[Math.min(dynamicFrame, dynamicFrames.length - 1)].url ?? null : fallbackCloud;

  const frameScores = useJobJson<{ frames: FrameScore[] }>(jobId, artifactList, "anomaly/frame_scores.json");
  const geometricScores = useJobJson<{ frames: FrameScore[] }>(jobId, artifactList, "anomaly/geometric_scores.json");
  const selection = useJobJson<{ selected: string[]; mode: string }>(jobId, artifactList, "selection/selection.json");
  const cameraJson = useJobJson<Record<string, CameraRecord>>(jobId, artifactList, "poses/cameras.json");
  const printability = useJobJson<Record<string, PrintReport>>(jobId, artifactList, "metrics/printability.json");
  const sidecar = useJobJson<MeshSidecar>(jobId, artifactList, activeVariant ? `meshes/${activeVariant}.geometry.json` : "");
  const dynamicSummary = useJobJson<{ frames: { frame: string; timestampMs: number; dynamicFraction: number; points: number }[] }>(jobId, artifactList, "dynamic/dynamic_summary.json");

  const compareArtifacts = useQuery({
    queryKey: ["artifacts", compareJob],
    enabled: !!compareJob,
    queryFn: async () => unwrap(await api.GET("/reconstructions/{jobId}/artifacts", { params: { path: { jobId: compareJob }, query: { kind: "mesh" } } })),
  });
  const compareUrl = compareArtifacts.data?.find((a) => (a.meta as { format?: string }).format === "glb")?.url ?? null;

  const geometricById = useMemo(() => new Map((geometricScores.data?.frames ?? []).map((f) => [f.id, f])), [geometricScores.data]);
  const cameras: CameraMarker[] = useMemo(() => {
    const scale = sidecar.data?.metadata?.cameraScale ?? 1;
    return Object.entries(cameraJson.data ?? {}).map(([name, record]) => ({
      name,
      center: record.center.map((c) => c * scale) as [number, number, number],
      rotation: record.rotation,
      anomaly: geometricById.get(name)?.combinedScore,
    }));
  }, [cameraJson.data, sidecar.data, geometricById]);
  const selectedSet = useMemo(() => new Set(selection.data?.selected ?? []), [selection.data]);
  const activeFrameScore = frameScores.data?.frames.find((f) => f.id === activeFrame);
  const activeFrameImage = artifactList.find((a) => a.kind === "frame-selected" && a.relativePath.endsWith(`/${activeFrame}`))?.url;

  const cancel = useMutation({ mutationFn: async () => unwrap(await api.POST("/reconstructions/{jobId}/cancel", { params: { path: { jobId } } })), onSuccess: () => job.refetch() });
  const retry = useMutation({ mutationFn: async () => unwrap(await api.POST("/reconstructions/{jobId}/retry", { params: { path: { jobId } } })), onSuccess: () => job.refetch() });

  const units = sidecar.data?.units ?? "arbitrary";
  const data = job.data;

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b px-4 py-2" style={{ borderColor: "var(--border)" }}>
        <div className="flex items-center gap-3">
          {data && <Link href={`/projects/${data.projectId}`} className="muted text-[12px] hover:underline">← project</Link>}
          <span className="mono text-[13px]">{jobId.slice(0, 8)}</span>
          {data && (
            <>
              <span className="tag">{data.mode}</span>
              <span className="muted text-[12px]">{data.profile} / {data.objective} · attempt {data.attempt}</span>
              <StatusTag status={data.status} />
              {data.status === "running" && <span className="muted text-[12px]">{data.currentStage}{data.progress != null ? ` · ${Math.round(data.progress * 100)}%` : " · working"}</span>}
            </>
          )}
        </div>
        <div className="flex gap-2">
          {data && !finished && <button className="btn" onClick={() => cancel.mutate()} disabled={cancel.isPending}>Cancel</button>}
          {data && (data.status === "failed" || data.status === "cancelled") && <button className="btn btn-primary" onClick={() => retry.mutate()} disabled={retry.isPending}>Retry from checkpoint</button>}
        </div>
      </div>
      {data?.error && (
        <div className="border-b px-4 py-2 text-[12px]" style={{ borderColor: "var(--border)", color: "var(--color-danger)" }}>
          {data.actionableError ?? data.error}
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <div className="flex flex-wrap items-center gap-3 border-b px-3 py-1.5" style={{ borderColor: "var(--border)" }}>
            <select className="input !w-auto" value={activeVariant ?? ""} onChange={(e) => setVariant(e.target.value)} disabled={!variants.length}>
              {variants.map((v) => <option key={v}>{v}</option>)}
              {!variants.length && <option value="">{pointCloudUrl ? "point cloud" : "no mesh yet"}</option>}
            </select>
            <select className="input !w-auto" value={colorMode} onChange={(e) => setColorMode(e.target.value as ColorMode)}>
              <option value="vertex">{sidecar.data?.metadata?.texture ? "Photo texture" : "Colour"}</option>
              <option value="confidence">Confidence</option>
              <option value="provenance">Provenance</option>
              <option value="observations">Observation count</option>
              <option value="solid">Solid</option>
            </select>
            <Toggle label="Wireframe" value={wireframe} onChange={setWireframe} />
            <Toggle label="Vertices" value={showPoints} onChange={setShowPoints} />
            <Toggle label="Normals" value={showNormals} onChange={setShowNormals} />
            <Toggle label="Bounds" value={showBounds} onChange={setShowBounds} />
            <Toggle label="Cameras" value={showCameras} onChange={setShowCameras} disabled={!cameras.length} />
            <Toggle label="Measure" value={measuring} onChange={setMeasuring} />
            <select className="input !w-auto" value={compareJob} onChange={(e) => setCompareJob(e.target.value)}>
              <option value="">Compare with…</option>
              {projectJobs.data?.filter((j) => j.id !== jobId && j.status === "completed").map((j) => <option key={j.id} value={j.id}>{j.mode} {j.id.slice(0, 6)}</option>)}
            </select>
          </div>
          <div className="relative min-h-0 flex-1">
            <Viewer
              meshUrl={meshUrl}
              view={meshUrl ? viewFor(sidecar.data) : null}
              pointCloudUrl={meshUrl ? null : pointCloudUrl}
              compareUrl={compareUrl}
              colorMode={colorMode}
              wireframe={wireframe}
              showPoints={showPoints}
              showNormals={showNormals}
              showBounds={showBounds}
              showCameras={showCameras}
              measuring={measuring}
              cameras={cameras}
              highlightCamera={activeFrame}
              units={units}
              onMeshInfo={setMeshInfo}
              onMeasure={setMeasured}
            />
            <div className="panel absolute bottom-3 left-3 p-2 text-[11px]" style={{ background: "color-mix(in srgb, var(--surface-1) 85%, transparent)" }}>
              {meshInfo && (
                <div className="mono mb-1">
                  {meshInfo.vertices.toLocaleString()} v · {meshInfo.faces.toLocaleString()} f · {meshInfo.size.map((s) => s.toPrecision(3)).join(" × ")} {units}
                </div>
              )}
              {sidecar.data && (
                <div style={{ color: sidecar.data.metricCalibrated ? "var(--color-ok)" : "var(--color-amber)" }}>
                  {sidecar.data.metricCalibrated ? `metric scale · ${sidecar.data.scaleSource}` : sidecar.data.scaleSource ? `estimated scale (uncalibrated) · ${sidecar.data.scaleSource}` : "arbitrary scale (no metric reference)"}
                </div>
              )}
              {measuring && <div style={{ color: "var(--color-amber)" }}>{measured != null ? `distance ${measured.toPrecision(4)} ${units}` : "click two surface points"}</div>}
              {colorMode === "provenance" && meshInfo && (
                <div className="mt-1 flex flex-col gap-0.5">
                  {provenanceClasses.filter((c) => meshInfo.provenanceCounts[c.code]).map((c) => (
                    <div key={c.code} className="flex items-center gap-1.5">
                      <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: c.color }} />
                      {c.label} · {((100 * meshInfo.provenanceCounts[c.code]) / meshInfo.vertices).toFixed(1)}% {c.observed ? "(observed)" : "(not observed)"}
                    </div>
                  ))}
                  {!Object.keys(meshInfo.provenanceCounts).length && <div className="muted">no provenance attribute in this file</div>}
                </div>
              )}
              {colorMode === "confidence" && <div className="muted">amber = low confidence → cyan = high</div>}
            </div>
          </div>
          {dynamicFrames.length > 0 && (
            <div className="flex items-center gap-3 border-t px-3 py-2 text-[12px]" style={{ borderColor: "var(--border)" }}>
              <span className="muted">Time</span>
              <input type="range" min={0} max={dynamicFrames.length - 1} value={dynamicFrame} onChange={(e) => setDynamicFrame(Number(e.target.value))} className="flex-1" />
              <span className="mono w-56 text-right">
                frame {dynamicFrame}
                {dynamicSummary.data?.frames[dynamicFrame] && ` · ${dynamicSummary.data.frames[dynamicFrame].timestampMs.toFixed(0)} ms · ${(100 * dynamicSummary.data.frames[dynamicFrame].dynamicFraction).toFixed(1)}% moving`}
              </span>
            </div>
          )}
          {frameScores.data && (
            <div className="border-t px-3 py-2" style={{ borderColor: "var(--border)" }}>
              <div className="muted mb-1 text-[11px] uppercase tracking-wider">Frame timeline · {frameScores.data.frames.length} frames · {selectedSet.size} selected ({selection.data?.mode})</div>
              <AnomalyTimeline frames={frameScores.data.frames} selected={selectedSet} active={activeFrame} onSelect={(id) => { setActiveFrame(id); setTab("anomalies"); }} />
            </div>
          )}
        </div>

        <aside className="flex w-96 shrink-0 flex-col border-l" style={{ borderColor: "var(--border)", background: "var(--surface-1)" }}>
          <div className="flex border-b text-[12px]" style={{ borderColor: "var(--border)" }}>
            {(["stages", "anomalies", "metrics", "export", "artifacts"] as const).map((name) => (
              <button key={name} className="flex-1 py-2 capitalize" style={{ borderBottom: tab === name ? "2px solid var(--color-accent)" : "2px solid transparent", color: tab === name ? "var(--text)" : "var(--text-muted)" }} onClick={() => setTab(name)}>
                {name}
              </button>
            ))}
          </div>
          <div className="min-h-0 flex-1 overflow-auto p-3 text-[12px]">
            {tab === "stages" && data && (
              <>
                <table className="mb-3 w-full">
                  <thead className="muted text-left text-[11px]">
                    <tr><th className="font-normal">Stage</th><th className="font-normal">Status</th><th className="text-right font-normal">Time</th><th className="text-right font-normal">Peak RSS</th></tr>
                  </thead>
                  <tbody>
                    {(data.stages as { name: string; status: string; progress: number | null; message: string | null; runtimeSeconds: number | null; peakRssBytes: number | null }[]).map((stage) => (
                      <tr key={stage.name} className="border-t" style={{ borderColor: "var(--border)" }} title={stage.message ?? undefined}>
                        <td className="mono py-1">{stage.name}</td>
                        <td>{stage.status}{stage.status === "running" && stage.progress != null ? ` ${Math.round(stage.progress * 100)}%` : ""}</td>
                        <td className="text-right">{formatSeconds(stage.runtimeSeconds)}</td>
                        <td className="text-right">{formatBytes(stage.peakRssBytes)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="muted mb-1 text-[11px] uppercase tracking-wider">Event log</div>
                <div className="mono max-h-96 overflow-auto rounded p-2 text-[10.5px]" style={{ background: "var(--surface-2)" }}>
                  {events.map((event) => (
                    <div key={event.id}>
                      <span className="muted">{event.type}</span> {[event.data.stage, event.data.status, event.data.message ?? event.data.kind ?? event.data.path].filter((part) => part != null).map(String).join(" · ")}
                    </div>
                  ))}
                </div>
              </>
            )}

            {tab === "anomalies" && (
              <>
                {!frameScores.data && <p className="muted">No per-frame anomaly analysis for this job (single-image modes have nothing to compare).</p>}
                {activeFrameScore && (
                  <div className="mb-3 rounded p-2" style={{ background: "var(--surface-2)" }}>
                    <div className="mono mb-1">{activeFrameScore.id}</div>
                    {activeFrameImage && <img src={activeFrameImage} alt={activeFrameScore.id} className="mb-2 w-full rounded" />}
                    <div>combined {activeFrameScore.combinedScore.toFixed(2)} · weight {activeFrameScore.weight.toFixed(3)} {activeFrameScore.hardRejected && <span style={{ color: "var(--color-danger)" }}>· hard rejected</span>}</div>
                    <div className="muted">{Object.entries(activeFrameScore.detectorScores).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(" · ")}</div>
                    {geometricById.get(activeFrameScore.id) && <div className="muted">geometry-conditioned {geometricById.get(activeFrameScore.id)!.combinedScore.toFixed(2)}</div>}
                    <ul className="mt-1 list-disc pl-4">{activeFrameScore.explanations.map((reason) => <li key={reason}>{reason}</li>)}</ul>
                  </div>
                )}
                {frameScores.data && (
                  <table className="w-full">
                    <thead className="muted text-left text-[11px]"><tr><th className="font-normal">Most anomalous</th><th className="text-right font-normal">Score</th><th className="text-right font-normal">Weight</th></tr></thead>
                    <tbody>
                      {[...frameScores.data.frames].sort((a, b) => b.combinedScore - a.combinedScore).slice(0, 25).map((frame) => (
                        <tr key={frame.id} className="cursor-pointer border-t" style={{ borderColor: "var(--border)" }} onClick={() => setActiveFrame(frame.id)}>
                          <td className="mono truncate py-1" style={{ maxWidth: 200 }}>{frame.id}</td>
                          <td className="text-right">{frame.combinedScore.toFixed(2)}</td>
                          <td className="text-right">{frame.weight.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                {cameraJson.data && (
                  <div className="muted mt-3">
                    {Object.keys(cameraJson.data).length} registered cameras · mean reprojection {(Object.values(cameraJson.data).reduce((s, c) => s + c.meanReprojectionErrorPx, 0) / Object.keys(cameraJson.data).length).toFixed(3)} px
                  </div>
                )}
              </>
            )}

            {tab === "metrics" && (
              <table className="w-full">
                <tbody>
                  {metrics.data?.map((metric) => (
                    <tr key={metric.name} className="border-t first:border-0" style={{ borderColor: "var(--border)" }} title={metric.details ? JSON.stringify(metric.details).slice(0, 600) : undefined}>
                      <td className="mono py-1">{metric.name}{metric.isProxy && <span className="tag ml-1" style={{ color: "var(--color-amber)" }}>proxy</span>}</td>
                      <td className="text-right">{metric.value != null ? Number(metric.value.toPrecision(4)) : "—"} {metric.unit}</td>
                    </tr>
                  ))}
                  {!finished && <tr><td className="muted">Metrics are recorded when the job completes.</td></tr>}
                </tbody>
              </table>
            )}

            {tab === "export" && <ExportPanel jobId={jobId} finished={data?.status === "completed"} variants={variants} printability={printability.data} units={units} />}

            {tab === "artifacts" && (
              <table className="w-full">
                <tbody>
                  {artifactList.map((artifact) => (
                    <tr key={artifact.id} className="border-t first:border-0" style={{ borderColor: "var(--border)" }}>
                      <td className="py-1">
                        <a className="mono hover:underline" href={artifact.url ?? undefined} target="_blank" rel="noreferrer">{artifact.relativePath}</a>
                        <div className="muted text-[10.5px]">{artifact.kind} · {artifact.stage}</div>
                      </td>
                      <td className="muted text-right">{formatBytes(artifact.sizeBytes)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}

function ExportPanel({ jobId, finished, variants, printability, units }: { jobId: string; finished: boolean; variants: string[]; printability?: Record<string, PrintReport>; units: string }) {
  const [format, setFormat] = useState<ExportFormat>("stl");
  const [variant, setVariant] = useState("");
  const [scaleToMm, setScaleToMm] = useState("");
  const [calibrated, setCalibrated] = useState(false);
  const [decimateTo, setDecimateTo] = useState("");
  const [hollow, setHollow] = useState("");
  const exportMesh = useMutation({
    mutationFn: async () =>
      unwrap(
        await api.POST("/reconstructions/{jobId}/exports", {
          params: { path: { jobId } },
          body: { format, variant: variant || null, scaleToMm: scaleToMm ? Number(scaleToMm) : null, calibrated, bustPlane: null, baseThickness: 3, hollowWallThickness: hollow ? Number(hollow) : null, decimateTo: decimateTo ? Number(decimateTo) : null },
        }),
      ) as { url: string; report: PrintReport },
  });
  const archive = useMutation({ mutationFn: async () => unwrap(await api.GET("/reconstructions/{jobId}/archive", { params: { path: { jobId } } })) as { url: string }, onSuccess: (r) => window.open(r.url, "_blank") });

  if (!finished) return <p className="muted">Exports are available after the job completes.</p>;
  const report = exportMesh.data?.report;
  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-2 gap-2">
        <div>
          <label className="muted mb-1 block text-[11px]">Format</label>
          <select className="input" value={format} onChange={(e) => setFormat(e.target.value as ExportFormat)}>
            {["stl", "3mf", "obj", "ply", "glb", "gltf"].map((f) => <option key={f}>{f}</option>)}
          </select>
        </div>
        <div>
          <label className="muted mb-1 block text-[11px]">Variant</label>
          <select className="input" value={variant} onChange={(e) => setVariant(e.target.value)}>
            <option value="">default (optimized)</option>
            {variants.map((v) => <option key={v}>{v}</option>)}
          </select>
        </div>
        <div>
          <label className="muted mb-1 block text-[11px]">Scale factor to mm (current: {units})</label>
          <input className="input" type="number" min={0} step="any" value={scaleToMm} onChange={(e) => setScaleToMm(e.target.value)} />
        </div>
        <div>
          <label className="muted mb-1 block text-[11px]">Decimate to faces</label>
          <input className="input" type="number" min={100} value={decimateTo} onChange={(e) => setDecimateTo(e.target.value)} />
        </div>
        <div>
          <label className="muted mb-1 block text-[11px]">Hollow wall (mesh units)</label>
          <input className="input" type="number" min={0} step="any" value={hollow} onChange={(e) => setHollow(e.target.value)} />
        </div>
        <label className="mt-5 flex items-center gap-1.5 text-[11px]">
          <input type="checkbox" checked={calibrated} onChange={(e) => setCalibrated(e.target.checked)} /> scale is a measured calibration
        </label>
      </div>
      <button className="btn btn-primary justify-center" disabled={exportMesh.isPending} onClick={() => exportMesh.mutate()}>{exportMesh.isPending ? "Exporting…" : "Export"}</button>
      {exportMesh.isError && <div style={{ color: "var(--color-danger)" }}>{(exportMesh.error as Error).message}</div>}
      {exportMesh.data && <a className="btn justify-center" href={exportMesh.data.url}>Download {format.toUpperCase()}</a>}
      {report && <ReportView name="export" report={report} />}
      {!report && printability && Object.entries(printability).map(([name, r]) => <ReportView key={name} name={name} report={r} />)}
      <button className="btn mt-3 justify-center" onClick={() => archive.mutate()} disabled={archive.isPending}>{archive.isPending ? "Packaging…" : "Download .yor project archive"}</button>
      {archive.isError && <div style={{ color: "var(--color-danger)" }}>{(archive.error as Error).message}</div>}
    </div>
  );
}

function ReportView({ name, report }: { name: string; report: PrintReport }) {
  return (
    <div className="rounded p-2" style={{ background: "var(--surface-2)" }}>
      <div className="mb-1 flex justify-between">
        <span className="mono">{name}</span>
        <span style={{ color: report.issues.length ? "var(--color-amber)" : "var(--color-ok)" }}>{report.issues.length ? `${report.issues.length} issues` : "print ready"}</span>
      </div>
      <div className="muted">
        watertight {String(report.watertight)} · volume {report.volume != null ? report.volume.toPrecision(4) : "—"} · bbox {report.boundingBox?.map((v) => v.toPrecision(3)).join(" × ")} {report.units}
      </div>
      <ul className="mt-1 list-disc pl-4">{report.issues.map((issue) => <li key={issue}>{issue}</li>)}</ul>
    </div>
  );
}
