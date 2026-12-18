# Builds the README figures from real run directories; every panel is read from pipeline outputs, nothing is simulated
import argparse
import json
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

textPrimary, textSecondary, gridInk, surface = "#191919", "#666666", "#e4e4e4", "#ffffff"
series = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac", "green": "#008a17", "violet": "#6a4ce2", "red": "#ec4647"}
blueRamp = LinearSegmentedColormap.from_list("blueRamp", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
orangeRamp = LinearSegmentedColormap.from_list("orangeRamp", ["#fde6d8", "#f9b48d", "#f47230", "#c4511a", "#7a2e0a"])
provenanceStyle = {2: ("monocular estimated", series["blue"]), 4: ("generative", series["orange"]), 5: ("interpolated", series["magenta"]), 7: ("repair generated", series["aqua"])}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": gridInk, "axes.labelcolor": textSecondary, "axes.titlecolor": textPrimary,
    "axes.titlesize": 10, "axes.titleweight": "bold", "xtick.color": textSecondary, "ytick.color": textSecondary, "axes.grid": False,
    "grid.color": gridInk, "grid.linewidth": 0.6, "figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface,
    "legend.frameon": False, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
})


def loadBundle(path: Path) -> dict:
    data = np.load(path)
    return {key.removeprefix("attr_"): data[key] for key in data.files if key != "header"} | {"header": json.loads(bytes(data["header"]).decode())}


def timestampOf(name: str) -> float:
    return float(re.search(r"_(\d+)ms", name).group(1))


def lookAt(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    return rotation, -rotation @ eye


# Painter's-algorithm rasteriser: Lambert-shaded triangles sorted far to near, drawn as one PolyCollection
def renderMesh(ax, positions: np.ndarray, faces: np.ndarray, vertexColors: np.ndarray, rotation: np.ndarray, translation: np.ndarray, focal: float = 1.0, shade: bool = True) -> None:
    camera = positions @ rotation.T + translation
    triangles = camera[faces]
    inFront = (triangles[:, :, 2] > 1e-3).all(axis=1)
    triangles, faceColors = triangles[inFront], vertexColors[faces[inFront]].mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    viewDirection = triangles.mean(axis=1)
    viewDirection /= np.linalg.norm(viewDirection, axis=1, keepdims=True)
    if shade:
        lambert = np.abs((normals * viewDirection).sum(axis=1))
        faceColors = faceColors * (0.35 + 0.65 * lambert)[:, None]
    order = np.argsort(-triangles[:, :, 2].mean(axis=1))
    projected = focal * triangles[:, :, :2] / triangles[:, :, 2:3]
    ax.add_collection(PolyCollection(projected[order], facecolors=np.clip(faceColors[order], 0, 1), edgecolors="none", antialiased=False))
    ax.set_xlim(projected[:, :, 0].min(), projected[:, :, 0].max())
    ax.set_ylim(projected[:, :, 1].max(), projected[:, :, 1].min())
    ax.set_aspect("equal")
    ax.axis("off")


def cameraFromJson(camera: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    return np.array(camera["rotation"]), np.array(camera["translation"]), camera["intrinsics"]


def frameImage(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def showImage(ax, image: np.ndarray, title: str | None = None) -> None:
    ax.imshow(image)
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left")


def colorbar(fig, mappable, ax, label: str) -> None:
    bar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, colors=textSecondary)
    bar.set_label(label, color=textSecondary, fontsize=8)


def save(fig, outputDir: Path, name: str) -> None:
    fig.savefig(outputDir / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", outputDir / name)


# Camera-based Umeyama alignment from the experiment runner maps the SfM gauge into ground-truth units
def groundTruthAlignment(runDir: Path, referenceDir: Path) -> tuple[np.ndarray, dict]:
    from yor.evaluation.experiments import cameraAlignment

    return cameraAlignment(runDir / "poses" / "cameras.json", referenceDir / "cameras.json")


# Open3D's Embree raycaster keeps ground-truth queries against the 330k-face reference fast
def referenceScene(referenceDir: Path):
    import open3d as o3d

    reference = o3d.io.read_triangle_mesh(str(referenceDir / "reference_static.ply"))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(reference))
    return scene


def surfaceError(positions: np.ndarray, transform: np.ndarray, referenceDir: Path) -> np.ndarray:
    import open3d as o3d

    aligned = (positions @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
    return referenceScene(referenceDir).compute_distance(o3d.core.Tensor(aligned)).numpy()


def figureSingleView(chairDir: Path, outputDir: Path) -> None:
    raw = loadBundle(chairDir / "meshes" / "object_optimized.npz")
    completed = loadBundle(chairDir / "meshes" / "object_completed.npz")
    inputCamera = np.array(raw["header"]["metadata"]["inputCameraPosition"])
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    showImage(axes[0], frameImage(chairDir / "observations" / "original" / "chair.png"), "(a) input photo")
    views = [(raw, inputCamera * 1.25 + np.array([0, 0.35, 0.35]), "(b) from the input camera"), (raw, -inputCamera * 1.25 + np.array([0, 0.35, 0.35]), "(c) from behind"), (completed, -inputCamera * 1.25 + np.array([0, -0.35, 0.35]), "(d) watertight variant, behind")]
    for ax, (bundle, eye, title) in zip(axes[1:], views):
        colors = provenanceColors(bundle["provenance"])
        rotation, translation = lookAt(eye, np.zeros(3), np.array([0.0, 0.0, 1.0]))
        renderMesh(ax, bundle["positions"], bundle["faces"], colors, rotation, translation)
        ax.set_title(title, loc="left")
    codes = sorted(set(np.unique(raw["provenance"])) | set(np.unique(completed["provenance"])))
    fig.legend(handles=[Patch(color=provenanceStyle[c][1], label=provenanceStyle[c][0]) for c in codes], loc="lower center", ncol=len(codes), bbox_to_anchor=(0.6, -0.04))
    save(fig, outputDir, "single-view-provenance.png")


def figureSampling(videoDir: Path, outputDir: Path) -> None:
    extraction = json.loads((videoDir / "observations" / "extraction_video0.json").read_text())
    info = extraction["video"]
    decoded = np.arange(info["frameCount"]) * 1000.0 / info["averageFps"]
    sampled = sorted(timestampOf(p.name) for p in (videoDir / "observations" / "extracted").glob("*.jpg"))
    selected = json.loads((videoDir / "selection" / "selection.json").read_text())["selected"]
    selectedTimes = sorted(timestampOf(n) for n in selected)
    rejected = [timestampOf(f["id"]) for f in json.loads((videoDir / "anomaly" / "frame_scores.json").read_text())["frames"] if f["hardRejected"]]
    fig = plt.figure(figsize=(13, 3.9))
    timeline = fig.add_axes([0.04, 0.56, 0.92, 0.42])
    rows = [("decoded frames", decoded, textSecondary), ("sampled every 50 ms", sampled, series["blue"]), ("hard-rejected", rejected, series["orange"]), ("selected keyframes", selectedTimes, series["aqua"])]
    for level, (label, times, color) in enumerate(rows):
        timeline.vlines(times, len(rows) - level - 0.35, len(rows) - level + 0.35, color=color, linewidth=1.2 if level < 3 else 2.4)
        timeline.text(-60, len(rows) - level, f"{label} ({len(times)})", ha="right", va="center", color=textPrimary, fontsize=8)
    timeline.set_xlim(0, info["durationMs"])
    timeline.set_ylim(0.4, len(rows) + 0.6)
    timeline.set_yticks([])
    timeline.spines["left"].set_visible(False)
    timeline.set_xlabel("presentation timestamp (ms)")
    for index, name in enumerate(sorted(selected, key=timestampOf)):
        ax = fig.add_axes([0.04 + index * 0.092, 0.0, 0.088, 0.33])
        showImage(ax, frameImage(videoDir / "observations" / "extracted" / name))
        ax.set_title(f"{timestampOf(name):.0f} ms", fontsize=8, fontweight="normal", color=textSecondary)
    save(fig, outputDir, "video-sampling.png")


def figureAnomaly(videoDir: Path, outputDir: Path) -> None:
    frames = json.loads((videoDir / "anomaly" / "frame_scores.json").read_text())["frames"]
    times = np.array([timestampOf(f["id"]) for f in frames])
    selected = {timestampOf(n) for n in json.loads((videoDir / "selection" / "selection.json").read_text())["selected"]}
    fig, axes = plt.subplots(4, 1, figsize=(13, 7.2), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1.1]})
    features = [("logSharpness", "log Laplacian variance"), ("brightness", "mean brightness")]
    for ax, (key, label) in zip(axes[:2], features):
        ax.plot(times, [f["features"][key] for f in frames], color=series["blue"], linewidth=2)
        ax.set_ylabel(label)
    combined = np.array([f["combinedScore"] for f in frames])
    rejected = np.array([f["hardRejected"] for f in frames])
    axes[2].vlines(times, 0, combined, color=np.where(rejected, series["orange"], series["blue"]), linewidth=2.2)
    axes[2].set_ylabel("combined anomaly A_t")
    axes[2].legend(handles=[Patch(color=series["blue"], label="kept"), Patch(color=series["orange"], label="hard-rejected (black frame)")], loc="upper right", ncol=2)
    axes[3].plot(times, [f["weight"] for f in frames], color=series["blue"], linewidth=2, label="soft weight w_t = exp(-λA_t)")
    axes[3].scatter(sorted(selected), [next(f["weight"] for f in frames if timestampOf(f["id"]) == t) for t in sorted(selected)], s=64, color=series["aqua"], edgecolor=surface, linewidth=2, zorder=3, label="selected keyframe")
    axes[3].set_ylabel("frame weight")
    axes[3].set_xlabel("timestamp (ms)")
    axes[3].legend(loc="lower right", ncol=2)
    for ax in axes:
        ax.grid(axis="y")
    axes[0].set_title("Per-frame evidence on the synthetic orbit video (120 samples at 50 ms)", loc="left")
    save(fig, outputDir, "anomaly-timeline.png")


def figureUtility(videoDir: Path, outputDir: Path) -> None:
    utilities = json.loads((videoDir / "selection" / "selection.json").read_text())["utilities"]
    terms = [("quality", "αQ", 1, series["blue"]), ("coverage", "βC", 1, series["aqua"]), ("gain", "γG", 1, series["green"]), ("anomaly", "−δA", -1, series["orange"]), ("redundancy", "−ηR", -1, series["violet"])]
    fig, ax = plt.subplots(figsize=(13, 3.8))
    steps = np.arange(1, len(utilities) + 1)
    positive, negative = np.zeros(len(steps)), np.zeros(len(steps))
    for key, label, sign, color in terms:
        values = np.array([u[key] for u in utilities])
        bottom = positive if sign > 0 else negative
        ax.bar(steps, sign * values, bottom=bottom, color=color, width=0.62, edgecolor=surface, linewidth=2, label=label)
        if sign > 0:
            positive = positive + values
        else:
            negative = negative - values
    ax.plot(steps, [u["utility"] for u in utilities], color=textPrimary, marker="o", markersize=6, linewidth=2, label="U_t (total)")
    ax.axhline(0, color=textSecondary, linewidth=0.8)
    ax.set_xticks(steps, [f"{i}\n{timestampOf(n):.0f} ms" for i, n in zip(steps, json.loads((videoDir / 'selection' / 'selection.json').read_text())['selected'])])
    ax.set_xlabel("greedy step and chosen frame")
    ax.set_ylabel("marginal utility terms")
    ax.grid(axis="y")
    ax.legend(ncol=6, loc="upper right")
    ax.set_title("Why each keyframe was chosen: marginal utility at the step it was added", loc="left")
    save(fig, outputDir, "keyframe-utility.png")


def figureRegional(videoDir: Path, outputDir: Path) -> None:
    regional = json.loads((videoDir / "anomaly" / "regional_weights.json").read_text())
    rows, columns = regional["grid"]
    names = sorted(regional["weights"], key=timestampOf)[:4]
    upper = float(np.array(list(regional["weights"].values())).max())
    fig, axes = plt.subplots(2, len(names), figsize=(13, 5.2), gridspec_kw={"hspace": 0.12, "wspace": 0.06})
    for column, name in enumerate(names):
        image = frameImage(videoDir / "observations" / "extracted" / name)
        grid = np.array(regional["weights"][name]).reshape(rows, columns)
        showImage(axes[0, column], image, f"{timestampOf(name):.0f} ms")
        for k in range(1, columns):
            axes[0, column].axvline(k * image.shape[1] / columns, color=surface, linewidth=1)
        for k in range(1, rows):
            axes[0, column].axhline(k * image.shape[0] / rows, color=surface, linewidth=1)
        heat = axes[1, column].imshow(grid, cmap=blueRamp, vmin=0, vmax=upper, aspect=image.shape[0] / image.shape[1] * columns / rows)
        for (r, c), value in np.ndenumerate(grid):
            axes[1, column].text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=8, color=surface if value > 0.55 * upper else textPrimary)
        axes[1, column].axis("off")
    colorbar(fig, heat, list(axes[1]), "regional weight w_tj")
    save(fig, outputDir, "regional-weights.png")


def figurePoses(videoDir: Path, referenceDir: Path, outputDir: Path) -> dict:
    transform, details = groundTruthAlignment(videoDir, referenceDir)
    truth = json.loads((referenceDir / "cameras.json").read_text())["frames"]
    estimated = json.loads((videoDir / "poses" / "cameras.json").read_text())
    sparse = loadBundle(videoDir / "pointclouds" / "sparse.npz")
    points = sparse["positions"] @ transform[:3, :3].T + transform[:3, 3]
    centres = np.array([c["center"] for c in estimated.values()]) @ transform[:3, :3].T + transform[:3, 3]
    eyes = np.array([f["eye"] for f in truth])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ax.scatter(points[:, 0], points[:, 2], s=2, c=sparse["colors"] / 255.0, linewidths=0)
    ax.plot(eyes[:, 0], eyes[:, 2], color=textSecondary, linewidth=2, label="ground-truth camera path")
    ax.scatter(centres[:, 0], centres[:, 2], s=70, color=series["blue"], edgecolor=surface, linewidth=2, zorder=3, label="COLMAP keyframe centres (aligned)")
    ax.set_aspect("equal")
    ax.set_xlabel("x (scene units)")
    ax.set_ylabel("z (scene units)")
    ax.legend(loc="lower left")
    ax.set_title(f"Top view: {len(points)} sparse points and {len(centres)} registered cameras", loc="left")
    names = sorted(estimated, key=timestampOf)
    errors = []
    for name in names:
        frame = min(truth, key=lambda f: abs(f["timestampMs"] - timestampOf(name)))
        centre = np.array(estimated[name]["center"]) @ transform[:3, :3].T + transform[:3, 3]
        errors.append(1000 * np.linalg.norm(centre - np.array(frame["eye"])))
    axes[1].bar(range(len(names)), errors, color=series["blue"], width=0.62)
    axes[1].set_xticks(range(len(names)), [f"{timestampOf(n):.0f}" for n in names], rotation=45)
    axes[1].set_xlabel("keyframe timestamp (ms)")
    axes[1].set_ylabel("camera-centre error (×10⁻³ scene units)")
    axes[1].grid(axis="y")
    axes[1].set_title(f"RMSE {details['cameraCentreRmse']:.4f} units · mean view error {details['meanViewAngleErrorDeg']:.2f}°", loc="left")
    save(fig, outputDir, "camera-poses.png")
    return details


def figureDense(videoDir: Path, outputDir: Path) -> None:
    stats = json.loads((videoDir / "dense" / "dense_stats.json").read_text())["views"]
    names = sorted(stats, key=timestampOf)[::3][:3]
    fig, axes = plt.subplots(len(names), 3, figsize=(13, 3.0 * len(names)), gridspec_kw={"wspace": 0.25})
    for row, name in zip(axes, names):
        depth = np.load(videoDir / "dense" / "depth" / name.replace(".jpg", ".npz"))
        image = cv2.resize(frameImage(videoDir / "observations" / "extracted" / name), depth["depth"].shape[::-1])
        showImage(row[0], image, f"{timestampOf(name):.0f} ms · paired with {timestampOf(stats[name]['neighbours'][0]):.0f} ms")
        valid = depth["depth"] > 0
        depthShown = np.where(valid, depth["depth"], np.nan)
        mappable = row[1].imshow(depthShown, cmap=blueRamp.reversed(), vmin=np.nanpercentile(depthShown, 2), vmax=np.nanpercentile(depthShown, 98))
        row[1].axis("off")
        row[1].set_title(f"SGBM depth in this view\n{valid.mean():.0%} valid · {stats[name]['sparseRelativeDepthError']:.2%} vs sparse", loc="left", fontsize=9)
        colorbar(fig, mappable, row[1], "depth (SfM units)")
        weights = row[2].imshow(np.where(valid, depth["weight"], np.nan), cmap=blueRamp, vmin=0)
        row[2].axis("off")
        row[2].set_title("per-pixel TSDF weight\n(agreement × frame × regional)", loc="left", fontsize=9)
        colorbar(fig, weights, row[2], "weight")
    save(fig, outputDir, "dense-stereo.png")


def figureTsdf(videoDir: Path, referenceDir: Path, outputDir: Path) -> dict:
    mesh = loadBundle(videoDir / "meshes" / "reconstruction_optimized.npz")
    transform, _ = groundTruthAlignment(videoDir, referenceDir)
    error = surfaceError(mesh["positions"], transform, referenceDir)
    cameras = json.loads((videoDir / "poses" / "cameras.json").read_text())
    name = sorted(cameras, key=timestampOf)[4]
    rotation, translation, _ = cameraFromJson(cameras[name])
    pullBack = translation + np.array([0.0, -0.4, 1.2])
    errorLimit = 0.10
    panels = [
        ("(a) keyframe", None),
        ("(b) fused mesh", mesh["colors"] / 255.0),
        ("(c) confidence W/(W+1)", blueRamp(mesh["confidence"] / mesh["confidence"].max())[:, :3]),
        ("(d) distance to ground truth", orangeRamp(np.clip(error / errorLimit, 0, 1))[:, :3]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), gridspec_kw={"wspace": 0.3})
    showImage(axes[0], frameImage(videoDir / "observations" / "extracted" / name), panels[0][0])
    for ax, (title, colors) in zip(axes[1:], panels[1:]):
        renderMesh(ax, mesh["positions"], mesh["faces"], colors, rotation, pullBack, shade=title.startswith("(b)"))
        ax.set_title(title, loc="left", fontsize=9)
    colorbar(fig, plt.cm.ScalarMappable(cmap=blueRamp, norm=plt.Normalize(0, mesh["confidence"].max())), axes[2], "confidence")
    colorbar(fig, plt.cm.ScalarMappable(cmap=orangeRamp, norm=plt.Normalize(0, errorLimit)), axes[3], f"scene units (clipped at {errorLimit:.2f})")
    save(fig, outputDir, "tsdf-mesh.png")
    confidence = mesh["confidence"]
    edges = np.quantile(confidence, np.linspace(0, 1, 11))
    bins = np.clip(np.digitize(confidence, edges[1:-1]), 0, 9)
    centres = [float(np.median(confidence[bins == b])) for b in range(10)]
    medians = [float(np.median(error[bins == b])) for b in range(10)]
    upper = [float(np.percentile(error[bins == b], 90)) for b in range(10)]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(centres, medians, color=series["blue"], marker="o", markersize=7, linewidth=2, label="median distance")
    ax.plot(centres, upper, color=series["orange"], marker="o", markersize=7, linewidth=2, label="90th percentile")
    ax.set_xlabel("vertex confidence (decile medians)")
    ax.set_ylabel("distance to ground truth (scene units)")
    ax.grid(axis="y")
    ax.legend()
    ax.set_title("Does fused confidence predict error?", loc="left")
    save(fig, outputDir, "confidence-vs-error.png")
    rank = np.corrcoef(np.argsort(np.argsort(confidence)), np.argsort(np.argsort(error)))[0, 1]
    return {"vertices": int(len(error)), "medianError": float(np.median(error)), "within2cm": float((error < 0.02).mean()), "within5cm": float((error < 0.05).mean()), "spearmanConfidenceError": float(rank), "deciles": list(zip(centres, medians, upper))}


def figureScene(sceneDir: Path, referenceDir: Path, outputDir: Path) -> dict:
    from yor.evaluation.metrics import depthError

    imagePath = next((sceneDir / "observations" / "original").glob("*.jpg"))
    data = np.load(sceneDir / "depth" / "depth.npz")
    intrinsics = json.loads((sceneDir / "calibration" / "intrinsics.json").read_text())
    frame = min(json.loads((referenceDir / "cameras.json").read_text())["frames"], key=lambda f: abs(f["timestampMs"] - timestampOf(imagePath.name)))
    height, width = data["depth"].shape
    rotation, translation = lookAt(np.array(frame["eye"]), np.array(frame["target"]), np.array([0.0, 1.0, 0.0]))
    focal = 0.5 * height / np.tan(np.deg2rad(frame["fovYDeg"]) / 2)
    v, u = np.mgrid[0:height, 0:width]
    rays = np.stack([(u + 0.5 - width / 2) / focal, (v + 0.5 - height / 2) / focal, np.ones_like(u, float)], axis=-1).reshape(-1, 3)
    worldRays = rays @ rotation
    import open3d as o3d

    directions = worldRays / np.linalg.norm(worldRays, axis=1, keepdims=True)
    rayTensor = o3d.core.Tensor(np.hstack([np.repeat(np.array(frame["eye"])[None], len(rays), 0), directions]).astype(np.float32))
    distance = referenceScene(referenceDir).cast_rays(rayTensor)["t_hit"].numpy()
    truthDepth = np.where(np.isfinite(distance), distance * (directions @ rotation[2]), np.nan)
    truthDepth = truthDepth.reshape(height, width)
    valid = data["mask"] & np.isfinite(truthDepth)
    metrics = depthError(data["depth"], np.nan_to_num(truthDepth), valid, medianScale=True)
    metricsRaw = depthError(data["depth"], np.nan_to_num(truthDepth), valid, medianScale=False)
    scale = np.median(truthDepth[valid] / data["depth"][valid])
    relativeError = np.where(valid, np.abs(scale * data["depth"] - truthDepth) / truthDepth, np.nan)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.3), gridspec_kw={"wspace": 0.3})
    showImage(axes[0], cv2.resize(frameImage(imagePath), (width, height)), "(a) single frame")
    limits = (np.nanpercentile(truthDepth, 2), np.nanpercentile(truthDepth, 98))
    depthMap = axes[1].imshow(np.where(data["mask"], data["depth"], np.nan), cmap=blueRamp.reversed(), vmin=limits[0] / scale, vmax=limits[1] / scale)
    axes[1].set_title("(b) MoGe-2 metric depth", loc="left")
    colorbar(fig, depthMap, axes[1], "m (estimated)")
    axes[2].imshow((np.where(data["mask"][..., None], data["normals"], -1) * 0.5 + 0.5).clip(0, 1))
    axes[2].set_title("(c) MoGe-2 normals", loc="left")
    errorMap = axes[3].imshow(relativeError, cmap=orangeRamp, vmin=0, vmax=0.2)
    axes[3].set_title("(d) relative depth error", loc="left")
    colorbar(fig, errorMap, axes[3], "|scaled − true| / true")
    for ax in axes[1:]:
        ax.axis("off")
    save(fig, outputDir, "scene-depth.png")
    return {"frame": imagePath.name, "medianScaled": metrics, "unscaled": metricsRaw, "scaleToTruth": float(scale), "validPixels": int(valid.sum()), "focalUsed": float(intrinsics["fx"])}


def provenanceColors(provenance: np.ndarray) -> np.ndarray:
    colors = np.zeros((len(provenance), 3))
    for code, (_, hexColor) in provenanceStyle.items():
        colors[provenance == code] = matplotlib.colors.to_rgb(hexColor)
    return colors


# Scene mode on one synthetic frame: visible-only surface vs the layered completion, scored against the ground-truth mesh
def figureOcclusion(sceneDir: Path, referenceDir: Path, outputDir: Path, depthScale: float) -> dict:
    visible = loadBundle(sceneDir / "meshes" / "scene_surface.npz")
    completed = loadBundle(sceneDir / "meshes" / "scene_surface_completed.npz")
    view = np.array(json.loads((sceneDir / "meshes" / "scene_surface_completed.geometry.json").read_text())["view"]["rotation"])
    imagePath = next((sceneDir / "observations" / "original").glob("*.jpg"))
    frame = min(json.loads((referenceDir / "cameras.json").read_text())["frames"], key=lambda f: abs(f["timestampMs"] - timestampOf(imagePath.name)))
    # Hidden-surface truth: the synthetic ground's top face is the plane y = -0.5 inside |x|, |z| <= 2
    from yor.reconstruction.pointmap import backgroundDepth, occluderMask, selectHiddenDepth

    data = np.load(sceneDir / "depth" / "depth.npz")
    depth, mask = data["depth"], data["mask"]
    intrinsics = json.loads((sceneDir / "calibration" / "intrinsics.json").read_text())
    height, width = depth.shape
    cameraRotation, _ = lookAt(np.array(frame["eye"]), np.array(frame["target"]), np.array([0.0, 1.0, 0.0]))
    focal = 0.5 * height / np.tan(np.deg2rad(frame["fovYDeg"]) / 2)
    v, u = np.mgrid[0:height, 0:width]
    rays = np.stack([(u + 0.5 - width / 2) / focal, (v + 0.5 - height / 2) / focal, np.ones((height, width))], axis=-1)
    worldRays = rays @ cameraRotation
    eye = np.array(frame["eye"])
    along = (-0.5 - eye[1]) / worldRays[..., 1]
    hitPoint = eye + worldRays * along[..., None]
    floorDepth = np.where((along > 0) & (np.abs(hitPoint[..., 0]) <= 2) & (np.abs(hitPoint[..., 2]) <= 2), along, np.nan)
    background = backgroundDepth(np.where(mask, depth, np.nan))
    occluders = occluderMask(depth, mask, background, 0.04, 0.002)
    valid = mask & np.isfinite(depth)
    background, _, _ = selectHiddenDepth(depth, occluders, valid & ~(valid & (background > np.where(valid, depth, np.inf) * 1.04)), background)
    scored = occluders & np.isfinite(floorDepth)
    hiddenError = np.where(scored, np.abs(depthScale * background - floorDepth) / floorDepth, np.nan)
    visibleFloor = mask & ~occluders & np.isfinite(floorDepth) & (np.abs(depthScale * depth - floorDepth) / floorDepth < 0.5)
    visibleError = np.abs(depthScale * depth - floorDepth)[visibleFloor] / floorDepth[visibleFloor]
    interpolated = completed["provenance"] == 5
    centre = np.median(completed["positions"] @ view.T, axis=0)
    eye = centre + np.array([1.6, 1.1, 1.4])
    rotation, translation = lookAt(eye, centre, np.array([0.0, 1.0, 0.0]))
    rotation = rotation @ view
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), gridspec_kw={"wspace": 0.15})
    showImage(axes[0], frameImage(imagePath), "(a) single input frame")
    renderMesh(axes[1], visible["positions"], visible["faces"], visible["colors"] / 255.0, rotation, translation)
    axes[1].set_title("(b) visible surfaces only, orbited", loc="left")
    renderMesh(axes[2], completed["positions"], completed["faces"], provenanceColors(completed["provenance"]), rotation, translation)
    axes[2].set_title("(c) layered completion, provenance", loc="left")
    axes[3].imshow(cv2.resize(frameImage(imagePath), (width, height)) // 3 + 170)
    errorMap = axes[3].imshow(hiddenError, cmap=orangeRamp, vmin=0, vmax=0.2)
    axes[3].axis("off")
    axes[3].set_title("(d) hidden-floor depth error", loc="left")
    colorbar(fig, errorMap, axes[3], "|scaled − true| / true")
    fig.legend(handles=[Patch(color=provenanceStyle[c][1], label=provenanceStyle[c][0]) for c in (2, 5)], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    save(fig, outputDir, "occlusion-completion.png")
    return {"interpolatedVertices": int(interpolated.sum()), "visibleVertices": int((~interpolated).sum()), "occluderPixels": int(occluders.sum()), "scoredHiddenPixels": int(scored.sum()), "hiddenFloorAbsRelMedian": float(np.nanmedian(hiddenError)), "hiddenFloorAbsRelP90": float(np.nanpercentile(hiddenError, 90)), "visibleFloorAbsRelMedian": float(np.median(visibleError)), "depthScale": depthScale, "note": "per-pixel depth along the true camera rays; the hidden truth is the analytic ground plane y=-0.5, so pixels whose hidden surface is another object count as errors"}


def figureDynamic(dynamicDir: Path, outputDir: Path) -> None:
    summary = json.loads((dynamicDir / "dynamic" / "dynamic_summary.json").read_text())["frames"]
    sequence = np.load(dynamicDir / "dynamic" / "geometry_sequence.npz")
    offsets = sequence["frameOffsets"]
    picks = [0, len(summary) // 2, len(summary) - 1]
    fig = plt.figure(figsize=(14, 6.4))
    for column, index in enumerate(picks):
        entry = summary[index]
        imageAx = fig.add_axes([0.02 + column * 0.25, 0.53, 0.23, 0.42])
        showImage(imageAx, frameImage(dynamicDir / "observations" / "extracted" / entry["frame"]), f"{entry['timestampMs']:.0f} ms")
        pointAx = fig.add_axes([0.02 + column * 0.25, 0.05, 0.23, 0.42])
        start, end = offsets[index], offsets[index + 1]
        positions, labels = sequence["positions"][start:end], sequence["dynamicLabel"][start:end]
        pick = np.random.default_rng(0).choice(len(positions), min(40000, len(positions)), replace=False)
        positions, labels, colors = positions[pick], labels[pick], sequence["colors"][start:end][pick] / 255.0
        keep = positions[:, 2] > 1e-3
        u, v = positions[keep, 0] / positions[keep, 2], positions[keep, 1] / positions[keep, 2]
        gray = colors[keep].mean(axis=1, keepdims=True) * np.array([[1, 1, 1]]) * 0.6 + 0.4
        moving = labels[keep] == 1
        pointAx.scatter(u[~moving], v[~moving], s=0.6, c=gray[~moving], linewidths=0)
        pointAx.scatter(u[moving], v[moving], s=1.6, color=series["orange"], linewidths=0)
        pointAx.invert_yaxis()
        pointAx.set_aspect("equal")
        pointAx.axis("off")
        pointAx.set_title(f"points in frame-0 camera · {entry['dynamicFraction']:.1%} dynamic", loc="left", fontsize=9)
    traceAx = fig.add_axes([0.8, 0.56, 0.19, 0.36])
    times = [f["timestampMs"] for f in summary]
    traceAx.plot(times, [100 * f["dynamicFraction"] for f in summary], color=series["orange"], linewidth=2)
    traceAx.set_ylabel("dynamic points (%)")
    traceAx.grid(axis="y")
    traceAx.set_title("motion segmentation", loc="left")
    inlierAx = fig.add_axes([0.8, 0.08, 0.19, 0.36])
    inlierAx.plot(times[1:], [100 * f["inlierFraction"] for f in summary[1:]], color=series["blue"], linewidth=2)
    inlierAx.set_ylabel("RANSAC inliers (%)")
    inlierAx.set_xlabel("timestamp (ms)")
    inlierAx.grid(axis="y")
    inlierAx.set_title("frame-to-frame similarity fit", loc="left")
    fig.legend(handles=[Patch(color="#9a9a9a", label="static (grey from colour)"), Patch(color=series["orange"], label="labelled dynamic")], loc="lower left", ncol=2, bbox_to_anchor=(0.02, -0.02))
    save(fig, outputDir, "dynamic-segmentation.png")


# Unshaded ray-cast render of per-corner values (colours or UVs) through a camera looking at the origin
def rayRender(positions: np.ndarray, faces: np.ndarray, cornerValues: np.ndarray, eye: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    from yor.reconstruction.texture import PhotoCamera

    camera = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), eye, np.array([0.0, 0.0, 1.0]), 40.0)
    hit, triangle, weights, _ = camera.cast(positions, faces, side)
    return np.einsum("hwk,hwkc->hwc", weights, cornerValues[triangle]), hit


def figureTexture(runDir: Path, outputDir: Path, side: int = 420) -> dict:
    import trimesh

    from yor.evaluation.photometric import singleViewConsistency
    from yor.reconstruction.texture import sampleImage

    sidecar = json.loads((runDir / "meshes" / "object.geometry.json").read_text())
    projection = sidecar["metadata"]["textureProjection"]
    scale = projection["scale"]
    bundle = loadBundle(runDir / "meshes" / "object_optimized.npz")
    textured = next(iter(trimesh.load(runDir / "meshes" / "object.glb", force="scene").geometry.values()))
    texture = np.asarray(textured.visual.material.baseColorTexture.convert("RGB")).astype(np.float32)
    uvs = np.asarray(textured.visual.uv)
    inputEye = np.asarray(projection["cameraPosition"], float)
    angle = np.radians(65)
    sideEye = np.array([np.cos(angle) * 1.9, np.sin(angle) * 1.9, 0.5])
    prepared = cv2.cvtColor(cv2.imread(str(runDir / projection["image"])), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
    showImage(axes[0], cv2.resize(prepared, (side, side), interpolation=cv2.INTER_AREA), "(a) prepared input")
    panels = [(inputEye, "vertex", "(b) vertex colours, front"), (inputEye, "texture", "(c) texture, front"), (sideEye, "vertex", "(d) vertex colours, 65°"), (sideEye, "texture", "(e) texture, 65°")]
    for ax, (eye, kind, title) in zip(axes[1:], panels):
        if kind == "vertex":
            image, hit = rayRender(bundle["positions"] / scale, bundle["faces"], bundle["colors"][bundle["faces"]].astype(np.float64), eye, side)
        else:
            faces = np.asarray(textured.faces)
            uv, hit = rayRender(np.asarray(textured.vertices) / scale, faces, uvs[faces], eye, side)
            size = texture.shape[0]
            image = sampleImage(texture, (uv[..., 0] * size).ravel(), ((1 - uv[..., 1]) * size).ravel()).reshape(side, side, 3)
        image = np.where(hit[..., None], image, 255.0)
        showImage(ax, np.clip(image, 0, 255).astype(np.uint8), title)
    save(fig, outputDir, "single-view-texture.png")
    metrics = singleViewConsistency(runDir)
    return {**metrics, "texture": sidecar["metadata"].get("texture")}


def figureExperiments(experimentsDir: Path, outputDir: Path) -> None:
    rows = json.loads((experimentsDir / "frame-count" / "results.json").read_text())["rows"]
    order = ["interval-50ms", "interval-100ms", "interval-200ms", "uniform-selection"]
    labels = {"interval-50ms": "50 ms + utility", "interval-100ms": "100 ms + utility", "interval-200ms": "200 ms + utility", "uniform-selection": "50 ms + uniform (10)"}
    rows = sorted(rows, key=lambda r: order.index(r["variant"]))
    thresholds = [("fScore@0.02", "F @ 2 cm", series["blue"]), ("fScore@0.05", "F @ 5 cm", series["orange"]), ("fScore@0.1", "F @ 10 cm", series["aqua"])]
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={"width_ratios": [2, 1], "wspace": 0.35})
    x = np.arange(len(rows))
    for offset, (key, label, color) in zip((-0.26, 0, 0.26), thresholds):
        axes[0].bar(x + offset, [r[key] for r in rows], width=0.24, color=color, edgecolor=surface, linewidth=2, label=label)
    axes[0].set_xticks(x, [labels[r["variant"]] for r in rows])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("F-score")
    axes[0].grid(axis="y")
    axes[0].legend(ncol=3, loc="upper right")
    axes[0].set_title("Surface F-score against the ground-truth mesh (1 seed)", loc="left")
    axes[1].barh(x, [r["chamferL1"] for r in rows], color=series["blue"], height=0.5)
    axes[1].set_yticks(x, [labels[r["variant"]] for r in rows])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Chamfer L1 (scene units, lower is better)")
    axes[1].grid(axis="x")
    for i, r in enumerate(rows):
        axes[1].text(r["chamferL1"] + 0.003, i, f"{r['chamferL1']:.3f}", va="center", fontsize=8, color=textPrimary)
    save(fig, outputDir, "frame-count-results.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--synthetic", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    parser.add_argument("--only", default="", help="comma-separated figure names, e.g. texture; measurements are merged into the existing file")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    orbit, reference = args.runs / "orbit-video", args.synthetic / "orbit"
    measurementsPath = args.output / "measurements.json"
    measurements = json.loads(measurementsPath.read_text()) if measurementsPath.exists() else {}
    if args.only:
        if "texture" in args.only.split(","):
            measurements["texture"] = figureTexture(args.runs / "experiments" / "single-view" / "balanced-seed0-chair" / "run", args.output)
        measurementsPath.write_text(json.dumps(measurements, indent=1, default=float))
        raise SystemExit(0)
    measurements["texture"] = figureTexture(args.runs / "experiments" / "single-view" / "balanced-seed0-chair" / "run", args.output)
    figureSingleView(args.runs / "chair-fab", args.output)
    figureSampling(orbit, args.output)
    figureAnomaly(orbit, args.output)
    figureUtility(orbit, args.output)
    figureRegional(orbit, args.output)
    measurements["poses"] = figurePoses(orbit, reference, args.output)
    figureDense(orbit, args.output)
    measurements["tsdf"] = figureTsdf(orbit, reference, args.output)
    measurements["scene"] = figureScene(args.runs / "orbit-scene", reference, args.output)
    measurements["occlusion"] = figureOcclusion(args.runs / "orbit-scene", reference, args.output, measurements["scene"]["scaleToTruth"])
    figureDynamic(args.runs / "dyn1", args.output)
    figureExperiments(args.runs / "experiments", args.output)
    (args.output / "measurements.json").write_text(json.dumps(measurements, indent=1, default=float))
    print(json.dumps(measurements, indent=1, default=float))
