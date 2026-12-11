"use client";

import { useQuery } from "@tanstack/react-query";
import { unwrap } from "@yor/shared";
import { PageHeader } from "@/components/shell";
import { api } from "@/lib/api";

interface ModelEntry {
  modelId: string;
  task: string;
  sourceRepo: string;
  sourceRevision: string;
  weightsRepo: string | null;
  weightsRevision: string | null;
  license: string;
  commercialUse: boolean;
  sizeGb: number;
  requiresCuda: boolean;
  minRamGb: number;
  minVramGb: number;
  paper: string | null;
  notes: string;
  available: boolean;
  blockedReasons: string[];
}

export default function ModelsPage() {
  const models = useQuery({ queryKey: ["models"], queryFn: async () => unwrap(await api.GET("/models")) as unknown as ModelEntry[] });
  return (
    <div>
      <PageHeader title="Model Registry" subtitle="Pinned upstream revisions, licenses and availability on this server" />
      <div className="grid grid-cols-1 gap-3 p-6 xl:grid-cols-2">
        {models.isError && <div style={{ color: "var(--color-danger)" }}>{(models.error as Error).message}</div>}
        {models.data?.map((model) => (
          <div key={model.modelId} className="panel">
            <div className="panel-header">
              <span className="mono normal-case tracking-normal" style={{ color: "var(--text)" }}>{model.modelId}</span>
              <span style={{ color: model.available ? "var(--color-ok)" : "var(--color-amber)" }}>{model.available ? "available" : "blocked"}</span>
            </div>
            <div className="grid grid-cols-[110px_1fr] gap-y-1 p-3 text-[12px]">
              <span className="muted">Task</span>
              <span>{model.task}</span>
              <span className="muted">Source</span>
              <a className="mono truncate hover:underline" href={model.sourceRepo} target="_blank" rel="noreferrer">{model.sourceRepo.replace("https://", "")} @ {model.sourceRevision.slice(0, 10)}</a>
              {model.weightsRepo && (
                <>
                  <span className="muted">Weights</span>
                  <span className="mono truncate">{model.weightsRepo} @ {model.weightsRevision?.slice(0, 10)}</span>
                </>
              )}
              <span className="muted">License</span>
              <span style={{ color: model.commercialUse ? undefined : "var(--color-amber)" }}>{model.license}{model.commercialUse ? "" : " · non-commercial"}</span>
              <span className="muted">Resources</span>
              <span>{model.sizeGb} GB weights · {model.minRamGb} GB RAM{model.requiresCuda ? ` · CUDA ${model.minVramGb} GB VRAM` : " · CPU capable"}</span>
              {model.notes && (
                <>
                  <span className="muted">Notes</span>
                  <span>{model.notes}</span>
                </>
              )}
              {!model.available && (
                <>
                  <span className="muted">Blocked by</span>
                  <ul className="list-disc pl-4" style={{ color: "var(--color-amber)" }}>{model.blockedReasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
                </>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
