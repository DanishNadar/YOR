"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { unwrap, type Schemas } from "@yor/shared";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useState } from "react";
import { PageHeader, StatusTag } from "@/components/shell";
import { api, formatBytes } from "@/lib/api";

export default function ProjectPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const router = useRouter();
  const queryClient = useQueryClient();
  const [profile, setProfile] = useState<Schemas["RefineRequest"]["profile"]>("balanced");
  const [objective, setObjective] = useState<Schemas["RefineRequest"]["objective"]>("visual");
  const path = { params: { path: { projectId } } };
  const project = useQuery({ queryKey: ["project", projectId], queryFn: async () => unwrap(await api.GET("/projects/{projectId}", path)) });
  const observations = useQuery({ queryKey: ["observations", projectId], queryFn: async () => unwrap(await api.GET("/projects/{projectId}/observations", path)) });
  const jobs = useQuery({ queryKey: ["jobs", projectId], refetchInterval: 5000, queryFn: async () => unwrap(await api.GET("/projects/{projectId}/reconstructions", path)) });
  const versions = useQuery({ queryKey: ["versions", projectId], queryFn: async () => unwrap(await api.GET("/projects/{projectId}/versions", path)) });

  const refine = useMutation({
    mutationFn: async () => unwrap(await api.POST("/projects/{projectId}/refine", { ...path, body: { captureSessionIds: null, profile, objective } })),
    onSuccess: (job) => router.push(`/studio/${job.id}`),
  });
  const remove = useMutation({
    mutationFn: async () => {
      await api.DELETE("/projects/{projectId}", path);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["projects"] });
      router.replace("/projects");
    },
  });

  async function openObservation(observationId: string) {
    const result = unwrap(await api.GET("/projects/{projectId}/observations/{observationId}/url", { params: { path: { projectId, observationId } } })) as { url: string };
    window.open(result.url, "_blank", "noopener");
  }

  return (
    <div>
      <PageHeader
        title={project.data?.name ?? "Project"}
        subtitle={project.data ? `${project.data.subjectType} · created ${new Date(project.data.createdAt).toLocaleDateString()}` : undefined}
        actions={
          <>
            <Link className="btn" href={`/new?project=${projectId}`}>Add observations</Link>
            <button className="btn" style={{ color: "var(--color-danger)" }} onClick={() => confirm("Delete this project, its observations and all reconstructions?") && remove.mutate()}>Delete</button>
          </>
        }
      />
      <div className="grid grid-cols-1 gap-4 p-6 xl:grid-cols-2">
        <div className="panel">
          <div className="panel-header">
            <span>Reconstructions</span>
          </div>
          <table className="w-full text-[13px]">
            <tbody>
              {jobs.data?.map((job) => (
                <tr key={job.id} className="border-t first:border-0" style={{ borderColor: "var(--border)" }}>
                  <td className="px-3 py-2">
                    <Link className="mono text-[12px] hover:underline" href={`/studio/${job.id}`}>{job.id.slice(0, 8)}</Link>
                  </td>
                  <td className="mono text-[12px]">{job.mode}</td>
                  <td className="muted text-[12px]">{job.profile} / {job.objective}</td>
                  <td><StatusTag status={job.status} /></td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="flex items-end gap-2 border-t p-3" style={{ borderColor: "var(--border)" }}>
            <div>
              <label className="muted mb-1 block text-[11px]">Profile</label>
              <select className="input" value={profile} onChange={(e) => setProfile(e.target.value as Schemas["RefineRequest"]["profile"])}>
                {["fast", "balanced", "high-fidelity", "research"].map((p) => <option key={p}>{p}</option>)}
              </select>
            </div>
            <div>
              <label className="muted mb-1 block text-[11px]">Objective</label>
              <select className="input" value={objective} onChange={(e) => setObjective(e.target.value as Schemas["RefineRequest"]["objective"])}>
                {["visual", "fabrication", "spatial", "dynamic", "research"].map((o) => <option key={o}>{o}</option>)}
              </select>
            </div>
            <button className="btn btn-primary" disabled={!versions.data?.length || refine.isPending} onClick={() => refine.mutate()} title="Fuse all observations against the latest version as prior">
              Progressive refine
            </button>
          </div>
          {refine.isError && <div className="px-3 pb-3 text-[12px]" style={{ color: "var(--color-danger)" }}>{(refine.error as Error).message}</div>}
        </div>

        <div className="panel">
          <div className="panel-header">Versions</div>
          <table className="w-full text-[13px]">
            <tbody>
              {versions.data?.map((version) => (
                <tr key={version.id} className="border-t first:border-0" style={{ borderColor: "var(--border)" }}>
                  <td className="mono px-3 py-2">v{version.number}</td>
                  <td className="muted text-[12px]">{version.observationCount} observations</td>
                  <td className="muted text-[12px]">{version.note}</td>
                  <td>
                    <Link className="text-[12px] hover:underline" href={`/studio/${version.jobId}`}>open</Link>
                  </td>
                </tr>
              ))}
              {versions.data?.length === 0 && (
                <tr>
                  <td className="muted px-3 py-4 text-[12px]">No completed versions yet.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="panel xl:col-span-2">
          <div className="panel-header">
            <span>Original observations (preserved)</span>
            <span>{observations.data?.length ?? 0}</span>
          </div>
          <div className="max-h-96 overflow-auto">
            <table className="w-full text-[12px]">
              <tbody>
                {observations.data?.map((observation) => (
                  <tr key={observation.id} className="border-t first:border-0" style={{ borderColor: "var(--border)" }}>
                    <td className="mono px-3 py-1.5">
                      <button className="hover:underline" onClick={() => openObservation(observation.id)}>{observation.filename}</button>
                    </td>
                    <td className="muted">{observation.kind}</td>
                    <td className="muted">{observation.width && `${observation.width}×${observation.height}`}</td>
                    <td className="muted">{observation.durationMs ? `${(observation.durationMs / 1000).toFixed(1)} s` : ""}</td>
                    <td className="muted">{formatBytes(observation.sizeBytes)}</td>
                    <td className="mono muted" title={observation.sha256}>{observation.sha256.slice(0, 12)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
