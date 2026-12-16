from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

root = Path(__file__).resolve().parents[1]
experimentsDir = root / "runs" / "experiments"
researchDir = root / "docs" / "research"
figuresDir = root / "docs" / "figures"
textPrimary, textSecondary, gridInk, surface = "#191919", "#666666", "#e4e4e4", "#ffffff"
categorical = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

studies = ["frame-count", "anomaly-synthetic", "anomaly-fusion", "profiles", "single-view"]
# Primary quality per study (higher is better) with its axis label
qualityMetric = {
    "frame-count": ("fScore@0.05", "F-score @ 0.05 units vs ground truth"),
    "anomaly-synthetic": ("fScore@0.05", "F-score @ 0.05 units vs ground truth"),
    "anomaly-fusion": ("baselineF@1%", "F-score @ 1% diag. vs clean run"),
    "profiles": ("fScore@0.05", "F-score @ 0.05 units vs ground truth"),
    "single-view": ("texturePsnr", "texture PSNR vs input (dB)"),
}
stageGroups = {
    "input & frames": ["validation", "frame-extraction", "preprocessing", "fiducials"],
    "analysis & selection": ["anomaly", "geometric-anomaly", "keyframe-selection", "information-yield", "semantics", "regional-reliability"],
    "camera poses (SfM)": ["camera-poses"],
    "geometry (dense / model)": ["reconstruction", "depth", "bust", "dense", "fusion", "dense-reconstruction"],
    "mesh processing": ["mesh-optimization", "completion", "mesh-validation"],
    "export (incl. texture bake)": ["export"],
}
summaryColumns = [
    "wallSeconds", "peakRssGb", "storageMb", "vertices", "faces", "sfm.registeredImages", "sfm.meanReprojectionErrorPx", "cameraCentreRmse",
    "chamferL1", "precision@0.02", "fScore@0.02", "fScore@0.05", "fScore@0.1", "giyProxy",
    "baselineChamferPct", "baselineF@0.5%", "baselineF@1%", "baselineF@2%",
    "silhouetteIou", "vertexColourPsnr", "texturePsnr", "vertexColourSsim", "textureSsim", "textureSeconds", "triposr.inferenceSeconds", "triposr.extractionSeconds",
]


def styleAxis(ax) -> None:
    ax.set_facecolor(surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(gridInk)
    ax.tick_params(colors=textSecondary, labelsize=8)
    ax.grid(color=gridInk, linewidth=0.6)
    ax.set_axisbelow(True)


def loadRows(name: str) -> list[dict]:
    path = experimentsDir / name / "results.json"
    if not path.exists():
        return []
    rows = json.loads(path.read_text())["rows"]
    for row in rows:
        if row.get("peakRssBytes"):
            row["peakRssGb"] = row["peakRssBytes"] / 1024**3
        if row.get("storageBytes"):
            row["storageMb"] = row["storageBytes"] / 1024**2
    return rows


def groupKey(row: dict) -> str:
    return row["variant"] + (f" · {row['input']}" if row.get("input") else "")


# Mean, standard deviation and count per variant (and input) over seeds; failed runs are counted but not averaged
def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(groupKey(row), []).append(row)
    result = []
    for key, members in groups.items():
        ok = [r for r in members if r.get("status") == "ok"]
        entry: dict = {"variant": members[0]["variant"], "input": members[0].get("input"), "runs": len(members), "failed": len(members) - len(ok)}
        for column in summaryColumns:
            values = [float(r[column]) for r in ok if isinstance(r.get(column), (int, float))]
            if values:
                entry[column] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None, "n": len(values)}
        stageTotals = {}
        for group, names in stageGroups.items():
            values = [sum(r.get(f"stage.{n}", 0.0) or 0.0 for n in names) for r in ok]
            if values:
                stageTotals[group] = float(np.mean(values))
        known = {f"stage.{n}" for names in stageGroups.values() for n in names}
        other = [sum(v for k, v in r.items() if k.startswith("stage.") and k not in known) for r in ok]
        if other and max(other) > 0:
            stageTotals["other"] = float(np.mean(other))
        entry["stageSeconds"] = stageTotals
        result.append(entry)
    return result


def formatCell(entry: dict, column: str, digits: int) -> str:
    stat = entry.get(column)
    if stat is None:
        return "–"
    text = f"{stat['mean']:.{digits}f}"
    return text + (f" ± {stat['sd']:.{digits}f}" if stat.get("sd") is not None else "")


def markdownTable(entries: list[dict], columns: list[tuple[str, str, int]]) -> str:
    header = "| Variant | Runs | " + " | ".join(label for _, label, _ in columns) + " |"
    lines = [header, "|" + "---|" * (len(columns) + 2)]
    for entry in entries:
        name = entry["variant"] + (f" ({entry['input']})" if entry.get("input") else "")
        runs = f"{entry['runs'] - entry['failed']}/{entry['runs']}"
        lines.append(f"| {name} | {runs} | " + " | ".join(formatCell(entry, c, d) for c, _, d in columns) + " |")
    return "\n".join(lines)


tableColumns = {
    "frame-count": [("wallSeconds", "Wall s", 1), ("peakRssGb", "Peak RSS GB", 2), ("sfm.registeredImages", "Registered", 0), ("chamferL1", "Chamfer L1", 4), ("fScore@0.02", "F@0.02", 3), ("fScore@0.05", "F@0.05", 3), ("fScore@0.1", "F@0.1", 3), ("cameraCentreRmse", "Cam. RMSE", 4)],
    "anomaly-synthetic": [("wallSeconds", "Wall s", 1), ("peakRssGb", "Peak RSS GB", 2), ("sfm.registeredImages", "Registered", 1), ("chamferL1", "Chamfer L1", 4), ("fScore@0.02", "F@0.02", 3), ("fScore@0.05", "F@0.05", 3), ("cameraCentreRmse", "Cam. RMSE", 4), ("baselineF@1%", "F@1% vs clean", 3)],
    "anomaly-fusion": [("wallSeconds", "Wall s", 1), ("peakRssGb", "Peak RSS GB", 2), ("sfm.registeredImages", "Registered", 1), ("sfm.meanReprojectionErrorPx", "Reproj. px", 3), ("giyProxy", "GIY proxy", 3), ("baselineChamferPct", "Chamfer vs clean (% diag.)", 2), ("baselineF@1%", "F@1% vs clean", 3)],
    "profiles": [("wallSeconds", "Wall s", 1), ("peakRssGb", "Peak RSS GB", 2), ("storageMb", "Storage MB", 0), ("sfm.registeredImages", "Registered", 0), ("faces", "Faces", 0), ("chamferL1", "Chamfer L1", 4), ("fScore@0.02", "F@0.02", 3), ("fScore@0.05", "F@0.05", 3), ("cameraCentreRmse", "Cam. RMSE", 4)],
    "single-view": [("wallSeconds", "Wall s", 1), ("triposr.extractionSeconds", "Extraction s", 1), ("textureSeconds", "Texture s", 1), ("peakRssGb", "Peak RSS GB", 2), ("faces", "Faces", 0), ("silhouetteIou", "Silhouette IoU", 3), ("vertexColourPsnr", "Vertex PSNR", 2), ("texturePsnr", "Texture PSNR", 2), ("vertexColourSsim", "Vertex SSIM", 3), ("textureSsim", "Texture SSIM", 3)],
}


def figureTimeQuality(summaries: dict[str, list[dict]]) -> None:
    present = [s for s in studies if summaries.get(s)]
    fig, axes = plt.subplots(1, len(present), figsize=(3.4 * len(present), 3.3), squeeze=False)
    for ax, study in zip(axes[0], present):
        styleAxis(ax)
        metric, label = qualityMetric[study]
        inputs = sorted({e.get("input") or "" for e in summaries[study]})
        for index, inputName in enumerate(inputs):
            entries = [e for e in summaries[study] if (e.get("input") or "") == inputName and e.get(metric) and e.get("wallSeconds")]
            if not entries:
                continue
            x = [e["wallSeconds"]["mean"] for e in entries]
            y = [e[metric]["mean"] for e in entries]
            ax.errorbar(x, y, xerr=[e["wallSeconds"]["sd"] or 0 for e in entries], yerr=[e[metric]["sd"] or 0 for e in entries], fmt="o", color=categorical[index], markersize=6, markeredgecolor=surface, markeredgewidth=1.5, elinewidth=1, capsize=0, label=inputName or None)
            for e, xi, yi in zip(entries, x, y):
                ax.annotate(e["variant"], (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=7, color=textPrimary)
        ax.set_title(study, fontsize=9, color=textPrimary, loc="left")
        ax.set_xlabel("cold wall time (s)", fontsize=8, color=textSecondary)
        ax.set_ylabel(label, fontsize=8, color=textSecondary)
        ax.margins(x=0.25, y=0.2)
        if len(inputs) > 1:
            ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(figuresDir / "ablation-time-quality.png", dpi=150, facecolor=surface)
    plt.close(fig)


def figureStageTime(summaries: dict[str, list[dict]]) -> None:
    present = [s for s in studies if summaries.get(s)]
    heights = [max(1.0, 0.32 * len(summaries[s]) + 0.6) for s in present]
    fig, axes = plt.subplots(len(present), 1, figsize=(8.5, sum(heights) + 0.8), gridspec_kw={"height_ratios": heights}, squeeze=False)
    groups = list(stageGroups) + ["other"]
    for ax, study in zip(axes[:, 0], present):
        styleAxis(ax)
        ax.grid(axis="y", visible=False)
        entries = summaries[study]
        labels = [e["variant"] + (f" · {e['input']}" if e.get("input") else "") for e in entries]
        left = np.zeros(len(entries))
        for index, group in enumerate(groups):
            values = np.array([e["stageSeconds"].get(group, 0.0) for e in entries])
            if values.max() <= 0:
                continue
            ax.barh(labels, values, left=left, color=categorical[index] if index < len(categorical) else "#9a9a9a", edgecolor=surface, linewidth=2, height=0.62)
            left += values
        for y, total in enumerate(left):
            ax.annotate(f"{total:.0f} s", (total, y), textcoords="offset points", xytext=(4, -3), fontsize=7, color=textPrimary)
        ax.invert_yaxis()
        ax.set_title(study, fontsize=9, color=textPrimary, loc="left")
        ax.set_xlim(0, left.max() * 1.12 if left.max() > 0 else 1)
        ax.tick_params(axis="y", labelsize=7.5, colors=textPrimary)
    axes[-1, 0].set_xlabel("mean seconds per stage group (cold runs)", fontsize=8, color=textSecondary)
    handles = [Patch(color=categorical[i] if i < len(categorical) else "#9a9a9a", label=g) for i, g in enumerate(groups)]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / (sum(heights) + 0.8)))
    fig.savefig(figuresDir / "ablation-stage-time.png", dpi=150, facecolor=surface)
    plt.close(fig)


def main() -> None:
    researchDir.mkdir(parents=True, exist_ok=True)
    (researchDir / "data").mkdir(exist_ok=True)
    summaries, tables = {}, []
    for study in studies:
        rows = loadRows(study)
        if not rows:
            print(f"skipping {study}: no results", file=sys.stderr)
            continue
        columns = ["variant", "input", "seed", "status", "corrupted"] + [c for c in summaryColumns if any(c in r for r in rows)] + sorted({k for r in rows for k in r if k.startswith("stage.")}) + ["error"]
        with open(researchDir / "data" / f"{study}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
        summaries[study] = aggregate(rows)
        tables.append(f"### {study}\n\n{markdownTable(summaries[study], tableColumns[study])}\n")
    environment = next((json.loads((experimentsDir / s / "results.json").read_text())["environment"] for s in studies if (experimentsDir / s / "results.json").exists()), {})
    (researchDir / "data" / "ablations.json").write_text(json.dumps({"environment": environment, "studies": summaries}, indent=1), encoding="utf-8")
    (researchDir / "ablation-tables.md").write_text("# Ablation tables (generated)\n\nWritten by `scripts/analyze_experiments.py` from `runs/experiments/*/results.json`. Values are mean ± sample SD over seeds; runs are cold (no cached stages).\n\n" + "\n".join(tables), encoding="utf-8")
    figureTimeQuality(summaries)
    figureStageTime(summaries)
    print("\n".join(tables))


if __name__ == "__main__":
    main()
