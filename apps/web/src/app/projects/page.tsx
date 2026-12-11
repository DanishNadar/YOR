"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { unwrap } from "@yor/shared";
import Link from "next/link";
import { useState } from "react";
import { PageHeader } from "@/components/shell";
import { api } from "@/lib/api";

const subjectTypes = ["object", "face", "person", "scene", "dynamic"] as const;

export default function ProjectsPage() {
  const queryClient = useQueryClient();
  const [name, setName] = useState("");
  const [subjectType, setSubjectType] = useState<(typeof subjectTypes)[number]>("object");
  const projects = useQuery({ queryKey: ["projects"], queryFn: async () => unwrap(await api.GET("/projects")) });
  const create = useMutation({
    mutationFn: async () => unwrap(await api.POST("/projects", { body: { name, subjectType, description: null } })),
    onSuccess: () => {
      setName("");
      queryClient.invalidateQueries({ queryKey: ["projects"] });
    },
  });

  return (
    <div>
      <PageHeader title="Projects" subtitle="Each project keeps its original observations, versions and reconstructions" />
      <div className="p-6">
        <div className="panel mb-4 flex items-end gap-2 p-3">
          <div className="flex-1">
            <label className="muted mb-1 block text-[12px]">Name</label>
            <input className="input" value={name} onChange={(e) => setName(e.target.value)} />
          </div>
          <div className="w-40">
            <label className="muted mb-1 block text-[12px]">Subject</label>
            <select className="input" value={subjectType} onChange={(e) => setSubjectType(e.target.value as (typeof subjectTypes)[number])}>
              {subjectTypes.map((type) => <option key={type}>{type}</option>)}
            </select>
          </div>
          <button className="btn btn-primary" disabled={!name || create.isPending} onClick={() => create.mutate()}>Create project</button>
        </div>
        <div className="panel">
          <table className="w-full text-[13px]">
            <thead className="muted text-left text-[11px]">
              <tr>
                <th className="px-3 py-2 font-normal">Name</th>
                <th className="font-normal">Subject</th>
                <th className="font-normal">Updated</th>
              </tr>
            </thead>
            <tbody>
              {projects.data?.map((project) => (
                <tr key={project.id} className="border-t" style={{ borderColor: "var(--border)" }}>
                  <td className="px-3 py-2">
                    <Link className="hover:underline" href={`/projects/${project.id}`}>{project.name}</Link>
                  </td>
                  <td className="mono text-[12px]">{project.subjectType}</td>
                  <td className="muted text-[12px]">{new Date(project.updatedAt).toLocaleString()}</td>
                </tr>
              ))}
              {projects.data?.length === 0 && (
                <tr>
                  <td colSpan={3} className="muted px-3 py-6 text-center">No projects yet.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
