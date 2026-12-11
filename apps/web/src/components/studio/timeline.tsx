"use client";

import { useState } from "react";

export interface FrameScore {
  id: string;
  combinedScore: number;
  weight: number;
  hardRejected: boolean;
  detectorScores: Record<string, number>;
  explanations: string[];
}

// Per-frame anomaly bars along capture order; selected keyframes are marked beneath, rejected frames use the status colour plus a text label
export function AnomalyTimeline({ frames, selected, active, onSelect }: { frames: FrameScore[]; selected: Set<string>; active: string | null; onSelect: (id: string) => void }) {
  const [hover, setHover] = useState<number | null>(null);
  const height = 96;
  const plotHeight = 72;
  const maxScore = Math.max(1, ...frames.map((f) => f.combinedScore));
  const barWidth = Math.max(2, Math.min(14, 900 / Math.max(frames.length, 1) - 2));
  const width = frames.length * (barWidth + 2);
  const hovered = hover != null ? frames[hover] : null;

  return (
    <div className="relative">
      <div className="overflow-x-auto">
        <svg width={Math.max(width, 200)} height={height} role="img" aria-label="Per-frame anomaly score">
          <line x1={0} x2={width} y1={plotHeight} y2={plotHeight} stroke="var(--border)" />
          {frames.map((frame, index) => {
            const barHeight = Math.max(1, (frame.combinedScore / maxScore) * (plotHeight - 4));
            const x = index * (barWidth + 2);
            const color = frame.hardRejected ? "var(--color-danger)" : frame.id === active ? "#ffffff" : "var(--color-accent)";
            return (
              <g key={frame.id} onMouseEnter={() => setHover(index)} onMouseLeave={() => setHover(null)} onClick={() => onSelect(frame.id)} style={{ cursor: "pointer" }}>
                <rect x={x - 1} y={0} width={barWidth + 2} height={height} fill="transparent" />
                <rect x={x} y={plotHeight - barHeight} width={barWidth} height={barHeight} rx={Math.min(2, barWidth / 2)} fill={color} opacity={hover === index ? 1 : 0.85} />
                {selected.has(frame.id) && <rect x={x} y={plotHeight + 6} width={barWidth} height={4} rx={1} fill="var(--color-cyan)" />}
              </g>
            );
          })}
        </svg>
      </div>
      <div className="muted mt-1 flex gap-4 text-[11px]">
        <span>Bar height: combined anomaly score (robust σ units)</span>
        <span><span style={{ color: "var(--color-cyan)" }}>▬</span> selected keyframe</span>
        <span><span style={{ color: "var(--color-danger)" }}>■</span> hard rejected</span>
      </div>
      {hovered && (
        <div className="panel pointer-events-none absolute left-2 top-0 z-10 max-w-sm p-2 text-[11px] shadow-lg">
          <div className="mono mb-1">{hovered.id}</div>
          <div>score {hovered.combinedScore.toFixed(2)} · weight {hovered.weight.toFixed(3)}{hovered.hardRejected ? " · hard rejected" : ""}{selected.has(hovered.id) ? " · selected" : ""}</div>
          {hovered.explanations.slice(0, 3).map((reason) => <div key={reason} className="muted">{reason}</div>)}
        </div>
      )}
    </div>
  );
}
