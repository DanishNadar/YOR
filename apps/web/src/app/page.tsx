"use client";

import { useQuery } from "@tanstack/react-query";
import { unwrap, type Job } from "@yor/shared";
import Link from "next/link";
import { PageHeader, StatusTag } from "@/components/shell";
import { api } from "@/lib/api";

export default function DashboardPage() {
  const dependencies = useQuery({ queryKey: ["dependencies"], queryFn: async () => unwrap(await api.GET("/health/dependencies")) as Record<string, string> });
  const projects = useQuery({ queryKey: ["projects"], queryFn: async () => unwrap(await api.GET("/projects")) });
  const recentJobs = useQuery({
    queryKey: ["recent-jobs", projects.data?.map((p) => p.id)],
    enabled: !!projects.data,
    refetchInterval: 5000,
    queryFn: async () => {
      const lists = await Promise.all(projects.data!.slice(0, 12).map(async (project) => (unwrap(await api.GET("/projects/{projectId}/reconstructions", { params: { path: { projectId: project.id } } })) as Job[]).map((job) => ({ ...job, projectName: project.name }))));
      return lists.flat().sort((a, b) => b.createdAt.localeCompare(a.createdAt)).slice(0, 15);
    },
  });
  const active = recentJobs.data?.filter((job) => job.status === "running" || job.status === "queued") ?? [];

  return (
    <div>
      <PageHeader title="Dashboard" subtitle="Active jobs, recent reconstructions and server capabilities" actions={<Link href="/new" className="btn btn-primary">New Reconstruction</Link>} />
      <div className="grid grid-cols-1 gap-4 p-6 xl:grid-cols-3">
        <div className="panel xl:col-span-2">
          <div className="panel-header">
            <span>Recent reconstructions</span>
            <span>{active.length} active</span>
          </div>
          <table className="w-full text-[13px]">
            <thead className="muted text-left text-[11px]">
              <tr>
                <th className="px-3 py-2 font-normal">Project</th>
                <th className="font-normal">Mode</th>
                <th className="font-normal">Status</th>
                <th className="font-normal">Stage</th>
                <th className="font-normal">Created</th>
              </tr>
            </thead>
            <tbody>
              {recentJobs.data?.map((job) => (
                <tr key={job.id} className="border-t" style={{ borderColor: "var(--border)" }}>
                  <td className="px-3 py-2">
                    <Link href={`/studio/${job.id}`} className="hover:underline">{job.projectName}</Link>
                  </td>
                  <td className="mono text-[12px]">{job.mode}</td>
                  <td><StatusTag status={job.status} /></td>
                  <td className="muted text-[12px]">
                    {job.currentStage ?? "—"}
                    {job.status === "running" && job.progress != null && ` · ${Math.round(job.progress * 100)}%`}
                  </td>
                  <td className="muted text-[12px]">{new Date(job.createdAt).toLocaleString()}</td>
                </tr>
              ))}
              {recentJobs.data?.length === 0 && (
                <tr>
                  <td colSpan={5} className="muted px-3 py-6 text-center">No reconstructions yet.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <div className="panel">
          <div className="panel-header">Server dependencies</div>
          <div className="p-3 text-[12px]">
            {dependencies.isError && <div style={{ color: "var(--color-danger)" }}>API unreachable: {(dependencies.error as Error).message}</div>}
            {dependencies.data &&
              Object.entries(dependencies.data).map(([name, state]) => (
                <div key={name} className="flex justify-between border-b py-1.5 last:border-0" style={{ borderColor: "var(--border)" }}>
                  <span className="mono">{name}</span>
                  <span style={{ color: state.startsWith("ok") || state === "available" ? "var(--color-ok)" : "var(--color-amber)" }}>{state}</span>
                </div>
              ))}
          </div>
        </div>
      </div>
    </div>
  );
}
