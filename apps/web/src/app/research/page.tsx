"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { unwrap } from "@yor/shared";
import { useState } from "react";
import { PageHeader, StatusTag } from "@/components/shell";
import { api } from "@/lib/api";

interface ExperimentRow {
  variant: string;
  seed: number;
  status: string;
  [key: string]: unknown;
}

interface ExperimentEntry {
  id: string;
  name: string;
  status: string;
  createdAt: string;
  results: { rows?: ExperimentRow[]; error?: string } | null;
}

const exampleConfig = {
  dataset: { path: "SceauxCastle/images" },
  base: { mode: "multi-image", profile: "fast", objective: "research" },
  seeds: [0],
  variants: [
    { name: "anomaly-soft", overrides: { anomaly: { rejection: "soft" } } },
    { name: "anomaly-off", overrides: { anomaly: { enabled: false } } },
    { name: "blur-corrupted", corruption: { type: "motionBlur", fraction: 0.3, severity: 0.5 } },
  ],
};

const preferredColumns = ["variant", "seed", "status", "wallSeconds", "sfm.registeredImages", "sfm.meanReprojectionErrorPx", "giyProxy", "coverage", "chamferL1", "fScore", "peakRssBytes"];

function formatCell(value: unknown): string {
  if (typeof value === "number") return Number.isInteger(value) ? value.toLocaleString() : value.toPrecision(4);
  return value == null ? "—" : String(value);
}

export default function ResearchPage() {
  const [name, setName] = useState("anomaly-ablation");
  const [configText, setConfigText] = useState(JSON.stringify(exampleConfig, null, 2));
  const [parseError, setParseError] = useState<string | null>(null);
  const experiments = useQuery({
    queryKey: ["experiments"],
    queryFn: async () => unwrap(await api.GET("/experiments")) as unknown as ExperimentEntry[],
    refetchInterval: (query) => (query.state.data?.some((e) => e.status === "running" || e.status === "queued") ? 4000 : false),
  });
  const launch = useMutation({
    mutationFn: async () => {
      let config: Record<string, unknown>;
      try {
        config = JSON.parse(configText);
        setParseError(null);
      } catch (error) {
        setParseError((error as Error).message);
        throw error;
      }
      return unwrap(await api.POST("/experiments", { body: { name, config } }));
    },
    onSuccess: () => experiments.refetch(),
  });

  return (
    <div>
      <PageHeader title="Research" subtitle="Ablations and corruption benchmarks over server-side datasets; every variant is a real pipeline run" />
      <div className="grid grid-cols-1 gap-4 p-6 xl:grid-cols-5">
        <div className="panel xl:col-span-2">
          <div className="panel-header">New experiment</div>
          <div className="flex flex-col gap-2 p-3">
            <input className="input" value={name} onChange={(e) => setName(e.target.value)} />
            <textarea className="input mono h-80 text-[11.5px]" value={configText} onChange={(e) => setConfigText(e.target.value)} spellCheck={false} />
            <p className="muted text-[11px]">dataset.path and reference are relative to the server datasets root. Corruptions: motionBlur, defocusBlur, underexposure, overexposure, compression, occlusion, dropFrames. The CLI equivalent is yor ablate config.yaml.</p>
            {parseError && <div className="text-[12px]" style={{ color: "var(--color-danger)" }}>Invalid JSON: {parseError}</div>}
            {launch.isError && !parseError && <div className="text-[12px]" style={{ color: "var(--color-danger)" }}>{(launch.error as Error).message}</div>}
            <button className="btn btn-primary justify-center" disabled={launch.isPending} onClick={() => launch.mutate()}>Run experiment</button>
          </div>
        </div>
        <div className="flex flex-col gap-4 xl:col-span-3">
          {experiments.data?.length === 0 && <div className="panel muted p-6 text-center text-[13px]">No experiments yet.</div>}
          {experiments.data?.map((experiment) => {
            const rows = experiment.results?.rows ?? [];
            const columns = preferredColumns.filter((column) => rows.some((row) => row[column] !== undefined));
            return (
              <div key={experiment.id} className="panel">
                <div className="panel-header">
                  <span className="normal-case tracking-normal" style={{ color: "var(--text)" }}>{experiment.name}</span>
                  <span className="flex items-center gap-2">{new Date(experiment.createdAt).toLocaleString()} <StatusTag status={experiment.status} /></span>
                </div>
                {experiment.results?.error && <div className="p-3 text-[12px]" style={{ color: "var(--color-danger)" }}>{experiment.results.error}</div>}
                {rows.length > 0 && (
                  <div className="overflow-x-auto">
                    <table className="w-full text-[12px]">
                      <thead className="muted text-left text-[11px]">
                        <tr>{columns.map((column) => <th key={column} className="px-2 py-1.5 font-normal">{column}{column === "giyProxy" && " (proxy)"}</th>)}</tr>
                      </thead>
                      <tbody>
                        {rows.map((row) => (
                          <tr key={`${row.variant}-${row.seed}`} className="border-t" style={{ borderColor: "var(--border)" }} title={typeof row.error === "string" ? row.error : undefined}>
                            {columns.map((column) => <td key={column} className="mono px-2 py-1">{formatCell(row[column])}</td>)}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
