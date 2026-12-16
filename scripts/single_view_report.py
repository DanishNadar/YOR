# Study tables, contact sheets and charts; personal photos go to the gitignored docs/research/private/, the rest to docs/figures/study/
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
textPrimary, textSecondary, gridInk, surface = "#191919", "#666666", "#e4e4e4", "#ffffff"
categorical = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
publicNames = {"armadillo", "bunny", "helmet", "monkey", "chair", "robot", "hamburger"}
geometryOrder = ["raw", "smooth", "relief-s0", "relief-s1", "relief-s1-vitl", "relief-s2-vitl", "full"]
sensitivityOrder = ["band-0.01", "relief-s1-vitl", "band-0.04", "band-0.08", "band-0.25", "strength-0.5", "strength-1.5", "no-smooth", "unseen-smooth-10", "unseen-smooth-25"]
textureOrder = ["vertex", "photo-2048", "photo-4096", "photo-l1-2048", "photo-adversarial-2048"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": gridInk, "axes.labelcolor": textSecondary, "axes.titlecolor": textPrimary,
    "axes.titlesize": 10, "axes.titleweight": "bold", "xtick.color": textSecondary, "ytick.color": textSecondary, "grid.color": gridInk,
    "grid.linewidth": 0.6, "figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface, "legend.frameon": False,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
})


def label(image: np.ndarray, text: str) -> np.ndarray:
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 30), (255, 255, 255), -1)
    cv2.putText(image, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
    return image


def tile(path: Path, side: int = 360) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        return np.full((side, side, 3), 255, np.uint8)
    height, width = image.shape[:2]
    scale = side / max(height, width)
    image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.full((side, side, 3), 255, np.uint8)
    top, left = (side - image.shape[0]) // 2, (side - image.shape[1]) // 2
    canvas[top : top + image.shape[0], left : left + image.shape[1]] = image
    return canvas


# Input, clay geometry before/after and textured views of one image
def contactSheet(name: str, studyDir: Path, outputPath: Path, resolution: int) -> None:
    renders = studyDir / name / "renders"
    prepared = studyDir / name / f"r{resolution}" / "prepared.png"
    rows = [
        [label(tile(prepared), "input (prepared)"), label(tile(renders / f"r{resolution}-raw-clay-front.png"), "TripoSR raw, front"), label(tile(renders / f"r{resolution}-full-clay-front.png"), "YOR full, front"),
         label(tile(renders / f"r{resolution}-raw-clay-side45.png"), "TripoSR raw, 45 deg"), label(tile(renders / f"r{resolution}-full-clay-side45.png"), "YOR full, 45 deg")],
        [label(tile(renders / "vertex-front.png"), "vertex colours, front"), label(tile(renders / "photo-4096-front.png"), "photo texture 4096, front"), label(tile(renders / "photo-4096-side90.png"), "photo texture, 90 deg"),
         label(tile(renders / "photo-4096-back.png"), "photo texture, back"), label(tile(renders / "photo-adversarial-2048-back.png"), "adversarial synthesis, back")],
    ]
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outputPath), np.vstack([np.hstack(row) for row in rows]))


def holdoutSheet(name: str, studyDir: Path, outputPath: Path) -> None:
    renders = studyDir / name / "renders"
    mask = cv2.imread(str(renders / "holdout-test-mask.png"), cv2.IMREAD_GRAYSCALE)
    columns = []
    for key, text in (("photo", "photo (target)"), ("model", "TripoSR colours"), ("l1", "L1 generator"), ("adversarial", "L1 + adversarial")):
        image = cv2.imread(str(renders / f"holdout-{key}.png"))
        if image is None or mask is None:
            return
        rows, cols = np.nonzero(mask)
        crop = image[max(rows.min() - 10, 0) : rows.max() + 10, max(cols.min() - 10, 0) : cols.max() + 10]
        columns.append(label(tile_from(crop), text))
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outputPath), np.hstack(columns))


def tile_from(image: np.ndarray, side: int = 360) -> np.ndarray:
    height, width = image.shape[:2]
    scale = side / max(height, width)
    image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((side, side, 3), 255, np.uint8)
    top, left = (side - image.shape[0]) // 2, (side - image.shape[1]) // 2
    canvas[top : top + image.shape[0], left : left + image.shape[1]] = image
    return canvas


def styleAxis(ax) -> None:
    ax.grid(axis="y")
    ax.set_axisbelow(True)


# Ground-truth metrics per geometry variant, one line per object (identity by direct label at the line end)
def figureGroundTruth(records: dict, outputPath: Path, resolution: str) -> None:
    objects = [n for n, r in records.items() if r["groundTruth"] and resolution in r["resolutions"]]
    if not objects:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    metrics = [("fScore@1%", "F-score @ 1% of diagonal (all surface)"), ("frontFScore@1%", "F-score @ 1% (surface the photo saw)"), ("frontNormalConsistency", "normal consistency (seen surface)")]
    for ax, (metric, title) in zip(axes, metrics):
        styleAxis(ax)
        for index, name in enumerate(objects):
            geometry = records[name]["resolutions"][resolution]["geometry"]
            variants = [v for v in geometryOrder if v in geometry]
            values = [geometry[v]["groundTruth"][metric] for v in variants]
            positions = [geometryOrder.index(v) for v in variants]
            ax.plot(positions, values, color=categorical[index], linewidth=2, marker="o", markersize=6, markeredgecolor=surface, markeredgewidth=1.5, label=name)
            ax.annotate(name, (positions[-1], values[-1]), textcoords="offset points", xytext=(6, 0), fontsize=8, color=textPrimary, va="center")
        ax.set_xticks(range(len(geometryOrder)), geometryOrder, rotation=30, ha="right")
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.3, len(geometryOrder) - 0.2)
    axes[0].legend(loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(outputPath, dpi=150)
    plt.close(fig)


# Perception-distortion view of the hold-out test: PSNR (fidelity) against patch-statistics distance (realism)
def figureHoldout(records: dict, outputPath: Path, names: list[str]) -> None:
    methods = [("model", "TripoSR colours", categorical[0]), ("l1", "L1 generator", categorical[1]), ("adversarial", "L1 + adversarial", categorical[2])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for metric, ax, title in (("psnr", axes[0], "PSNR on held-out seen surface (dB, higher = closer)"), ("highFrequencyRatio", axes[1], "high-frequency energy / photo's (1 = matched)"), ("patchSwd", axes[2], "7x7 patch SWD to photo (lower = more photo-like)")):
        styleAxis(ax)
        x = np.arange(len(names))
        for offset, (key, text, color) in zip((-0.26, 0, 0.26), methods):
            values = [records[n]["resolutions"][next(iter(records[n]["resolutions"]))].get("holdout", {}).get(key, {}).get(metric, np.nan) for n in names]
            ax.bar(x + offset, values, width=0.24, color=color, edgecolor=surface, linewidth=2, label=text)
        if metric == "highFrequencyRatio":
            ax.axhline(1.0, color=textSecondary, linewidth=1, linestyle="--")
        ax.set_xticks(x, names, rotation=30, ha="right")
        ax.set_title(title, loc="left")
    axes[0].legend(loc="lower left", ncol=1)
    fig.tight_layout()
    fig.savefig(outputPath, dpi=150)
    plt.close(fig)


def figureTiming(records: dict, outputPath: Path, names: list[str]) -> None:
    groups = ["TripoSR preprocess + inference", "TripoSR extraction", "MoGe-2 ViT-L depth", "geometry (smooth, subdivide, relief)", "UV atlas (4096)", "adversarial synthesis"]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(names) + 1.4))
    left = np.zeros(len(names))
    for index, group in enumerate(groups):
        values = []
        for name in names:
            record = records[name]
            entry = record["resolutions"][next(iter(record["resolutions"]))]
            timings = entry["base"]["timings"]
            values.append({
                groups[0]: timings["preprocessSeconds"] + timings["inferenceSeconds"], groups[1]: timings["extractionSeconds"],
                groups[2]: record["depth"]["moge2-vitl"]["seconds"], groups[3]: entry["geometry"].get("full", {}).get("seconds", 0.0),
                groups[4]: entry["texture"].get("photo-4096", {}).get("atlasSeconds", 0.0),
                groups[5]: entry["texture"].get("photo-adversarial-2048", {}).get("synthesis", {}).get("totalSeconds", 0.0),
            }[group])
        ax.barh(names, values, left=left, color=categorical[index], edgecolor=surface, linewidth=2, height=0.62, label=group)
        left += np.array(values)
    for y, total in enumerate(left):
        ax.annotate(f"{total:.0f} s", (total, y), textcoords="offset points", xytext=(4, -3), fontsize=8, color=textPrimary)
    ax.invert_yaxis()
    ax.set_xlabel("seconds (CPU, 12 cores; TripoSR at marching-cubes resolution 256)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    fig.tight_layout()
    fig.savefig(outputPath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fmt(value, digits=3) -> str:
    return "–" if value is None or (isinstance(value, float) and not np.isfinite(value)) else f"{value:.{digits}f}"


def tables(records: dict) -> str:
    lines = []
    lines.append("## Ground-truth geometry (resolution 256)\n")
    lines.append("| Object | Variant | Faces | Time s | F@1% | F@2% | Front F@1% | Chamfer % diag | Front normal consistency | Front normal error ° |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, record in records.items():
        if not record["groundTruth"]:
            continue
        geometry = record["resolutions"]["256"]["geometry"]
        for variant in geometryOrder + [v for v in sensitivityOrder if v not in geometryOrder]:
            if variant not in geometry:
                continue
            g, t = geometry[variant], geometry[variant]["groundTruth"]
            lines.append(f"| {name} | {variant} | {g['faces']:,} | {g['seconds']:.1f} | {fmt(t['fScore@1%'])} | {fmt(t['fScore@2%'])} | {fmt(t['frontFScore@1%'])} | {fmt(t['chamferL1Pct'], 2)} | {fmt(t['frontNormalConsistency'])} | {fmt(t['frontNormalErrorDeg'], 1)} |")
    lines.append("\n## TripoSR marching-cubes resolution 256 vs 320 (variant `full`)\n")
    lines.append("| Image | Res. | Extraction s | Peak RSS GB | Faces (full) | Silhouette IoU | F@1% | Front normal consistency |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, record in records.items():
        for resolution, entry in record["resolutions"].items():
            full = entry["geometry"].get("full", {})
            truth = full.get("groundTruth", {})
            lines.append(f"| {name} | {resolution} | {entry['base']['timings']['extractionSeconds']:.0f} | {entry['base']['peakRssBytes'] / 1024**3:.1f} | {full.get('faces', 0):,} | {fmt(full.get('silhouetteIou'))} | {fmt(truth.get('fScore@1%'))} | {fmt(truth.get('frontNormalConsistency'))} |")
    lines.append("\n## Texture variants (seen surface, from the input camera; 512 px)\n")
    lines.append("| Image | Variant | Front PSNR dB | Front SSIM | Photo texel fraction | Atlas s | Synthesis s |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, record in records.items():
        texture = record["resolutions"]["256"]["texture"]
        for variant in textureOrder:
            if variant in texture:
                t = texture[variant]
                lines.append(f"| {name} | {variant} | {fmt(t['frontPsnr'], 2)} | {fmt(t['frontSsim'])} | {fmt(t.get('photoTexelFraction'))} | {fmt(t.get('atlasSeconds'), 1)} | {fmt(t.get('synthesis', {}).get('totalSeconds'), 1)} |")
    lines.append("\n## Adversarial hold-out test (train on 65% of the seen surface, score the other 35%)\n")
    lines.append("| Image | Method | PSNR dB | SSIM | HF energy ratio | Patch SWD | Train s |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, record in records.items():
        holdout = record["resolutions"]["256"].get("holdout")
        if not holdout:
            continue
        for key in ("model", "l1", "adversarial"):
            h = holdout[key]
            lines.append(f"| {name} | {key} | {fmt(h['psnr'], 2)} | {fmt(h['ssim'])} | {fmt(h['highFrequencyRatio'], 2)} | {fmt(h['patchSwd'], 2)} | {fmt(holdout.get(f'{key}TrainSeconds'), 1) if key != 'model' else '–'} |")
    return "\n".join(lines) + "\n"


# Ground-truth scores of each relief-code iteration (scripts/single_view_iterate.py) next to the study's original run
def iterationTable(records: dict, iterations: dict) -> str:
    lines = ["\n## Relief-code iterations on the ground-truth objects\n", "Code versions are described in `docs/research/single-view-study.md`, section 5.\n","| Object | Code version | Variant | F@1% | Front F@1% | Front normal consistency |", "|---|---|---|---|---|---|"]
    for name, record in records.items():
        if not record["groundTruth"]:
            continue
        study = record["resolutions"]["256"]["geometry"]
        for label, variant in (("study (v1)", "raw"), ("study (v1)", "full"), ("study (v1)", "band-0.08"), ("study (v1)", "band-0.25")):
            t = study[variant]["groundTruth"]
            lines.append(f"| {name} | {label} | {variant} | {fmt(t['fScore@1%'])} | {fmt(t['frontFScore@1%'])} | {fmt(t['frontNormalConsistency'])} |")
        for tag, byName in iterations.items():
            for variant, info in byName.get(name, {}).items():
                t = info["groundTruth"]
                lines.append(f"| {name} | {tag} | {variant} | {fmt(t['fScore@1%'])} | {fmt(t['frontFScore@1%'])} | {fmt(t['frontNormalConsistency'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=root / "runs" / "study" / "single-view")
    args = parser.parse_args()
    records = {p.parent.name: json.loads(p.read_text()) for p in sorted(args.study.glob("*/results.json"))}
    iterations = json.loads((args.study / "iterations.json").read_text()) if (args.study / "iterations.json").exists() else {}
    publicDir, privateDir = root / "docs" / "figures" / "study", root / "docs" / "research" / "private"
    publicDir.mkdir(parents=True, exist_ok=True)
    privateDir.mkdir(parents=True, exist_ok=True)
    for name in records:
        target = publicDir if name in publicNames else privateDir
        contactSheet(name, args.study, target / f"{name}-sheet.jpg", 256)
        holdoutSheet(name, args.study, target / f"{name}-holdout.jpg")
    figureGroundTruth(records, publicDir / "ground-truth-geometry.png", "256")
    publicRecords = [n for n in records if n in publicNames]
    figureHoldout(records, publicDir / "holdout-public.png", publicRecords)
    figureTiming(records, publicDir / "timing-public.png", publicRecords)
    privateRecords = [n for n in records if n not in publicNames]
    if privateRecords:
        figureHoldout(records, privateDir / "holdout-private.png", privateRecords)
        figureTiming(records, privateDir / "timing-private.png", privateRecords)
    (root / "docs" / "research" / "single-view-tables.md").write_text("# Single-view study: generated tables\n\nWritten by `scripts/single_view_report.py` from `runs/study/single-view/*/results.json`.\n\n" + tables({n: r for n, r in records.items() if n in publicNames}) + iterationTable(records, iterations), encoding="utf-8")
    (privateDir / "single-view-tables-private.md").write_text("# Single-view study: private inputs (not committed)\n\n" + tables({n: r for n, r in records.items() if n not in publicNames}), encoding="utf-8")
    print(f"{len(records)} records")
