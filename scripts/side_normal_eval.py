# All-around normal evaluation of single-view jobs.
# gt: ray-cast normals of each job mesh against the ground-truth mesh from a ring of views (after scaled ICP), per view and per side.
# photo: no 3D truth exists, so the input view is scored against MoGe-2's predicted normals (a model estimate, not ground truth).
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from yor.core.representation import GeometryBundle
from yor.evaluation.views import alignToReference, compareNormalViews, lookAt, renderNormals, ringEyes, ringNormalErrors

azimuths = [0, 45, 90, 135, 180, 225, 270, 315]
candidates = {"triposr": "triposr_raw.npz", "prior": "prior_aligned.npz", "final": "raw.npz"}


def sideOf(azimuth: float) -> str:
    azimuth = azimuth % 360
    if azimuth in (0, 45, 315):
        return "front"
    if azimuth == 180:
        return "back"
    return "sides"


def loadReference(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    mesh.merge_vertices()
    return np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)


# Camera-frame RGB of a normal image (x right, y up, z toward the viewer), white background
def colourNormals(hit: np.ndarray, normals: np.ndarray, eye: np.ndarray, up: np.ndarray) -> np.ndarray:
    right, cameraUp, forward = lookAt(eye, np.zeros(3), up)
    local = np.stack([normals @ right, normals @ cameraUp, -(normals @ forward)], axis=-1)
    image = np.full(hit.shape + (3,), 255, np.uint8)
    image[hit] = np.clip((local[hit] + 1) * 127.5, 0, 255).astype(np.uint8)
    return image


def label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def evaluateGroundTruth(referenceDir: Path, jobDir: Path, side: int) -> tuple[dict, np.ndarray]:
    camera = json.loads((referenceDir / "camera.json").read_text())
    eye, up = np.asarray(camera["eye"], float), np.asarray(camera["up"], float)
    referencePositions, referenceFaces = loadReference(referenceDir / "reference.ply")
    result, sheetRows = {}, []
    for azimuth, elevation, viewEye in ringEyes(eye, np.zeros(3), up, azimuths, [10.0]):
        hit, normals = renderNormals(referencePositions, referenceFaces, viewEye, np.zeros(3), up, side, camera["fovyDegrees"])
        sheetRows.append([label(colourNormals(hit, normals, viewEye, up), f"truth {azimuth}")])
    for name, fileName in candidates.items():
        path = jobDir / "meshes" / fileName
        if not path.exists():
            continue
        bundle = GeometryBundle.load(path)
        transform, fitness = alignToReference(bundle.positions, bundle.faces, referencePositions, referenceFaces)
        positions = bundle.positions @ transform[:3, :3].T + transform[:3, 3]
        rows = ringNormalErrors(positions, bundle.faces, referencePositions, referenceFaces, eye, np.zeros(3), up, azimuths, [10.0, 40.0], side, camera["fovyDegrees"])
        summary = {"icpFitness": fitness, "views": rows}
        for group in ("front", "sides", "back"):
            chosen = [row for row in rows if sideOf(row["azimuthDeg"]) == group]
            summary[group] = {key: float(np.mean([row[key] for row in chosen])) for key in ("meanAngleDeg", "within20Deg", "silhouetteIou")}
        result[name] = summary
        for index, (azimuth, elevation, viewEye) in enumerate(ringEyes(eye, np.zeros(3), up, azimuths, [10.0])):
            hit, normals = renderNormals(positions, bundle.faces, viewEye, np.zeros(3), up, side, camera["fovyDegrees"])
            row = rows[index]
            sheetRows[index].append(label(colourNormals(hit, normals, viewEye, up), f"{name} {azimuth}: {row['meanAngleDeg']:.0f} deg"))
    sheet = np.concatenate([np.concatenate(column, axis=0) for column in sheetRows], axis=1)
    return result, sheet


# Input view only: rendered normals of the job mesh against MoGe-2 normals predicted from the photo, inside the foreground mask
def evaluatePhoto(jobDir: Path, depthModel: str) -> tuple[dict, np.ndarray]:
    from yor.models.registry import getAdapter

    geometry = json.loads((jobDir / "meshes" / "object.geometry.json").read_text())
    projection = geometry["metadata"]["textureProjection"]
    image = cv2.cvtColor(cv2.imread(str(jobDir / projection["image"])), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(jobDir / projection["mask"]), cv2.IMREAD_GRAYSCALE) > 127
    side = image.shape[0]
    eye, up = np.asarray(projection["cameraPosition"], float), np.asarray(projection["cameraUp"], float)
    scene = getAdapter(depthModel).run(image, resolutionLevel=9, maxSide=side)
    predicted = cv2.resize(scene.normals, (side, side), interpolation=cv2.INTER_LINEAR)
    right, cameraUp, forward = lookAt(eye, np.zeros(3), up)
    # MoGe normals are in the OpenCV camera frame (x right, y down, z forward)
    world = predicted[..., :1] * right + predicted[..., 1:2] * -cameraUp + predicted[..., 2:3] * forward
    world /= np.maximum(np.linalg.norm(world, axis=-1, keepdims=True), 1e-12)
    if (world[mask] @ forward).mean() > 0:
        world = -world
    referenceHit = mask & cv2.resize(scene.mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST).astype(bool)
    result, tiles = {}, [label(colourNormals(referenceHit, world, eye, up), f"{depthModel} (estimate)")]
    for name, fileName in candidates.items():
        path = jobDir / "meshes" / fileName
        if not path.exists():
            continue
        bundle = GeometryBundle.load(path)
        positions = bundle.positions / float(projection["scale"]) if name == "final" else bundle.positions
        hit, normals = renderNormals(positions, bundle.faces, eye, np.zeros(3), up, side, float(projection["fovyDegrees"]))
        result[name] = compareNormalViews(hit & mask, normals, referenceHit, world)
        tiles.append(label(colourNormals(hit, normals, eye, up), f"{name}: {result[name]['meanAngleDeg']:.0f} deg"))
    return result, np.concatenate(tiles, axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["gt", "photo"])
    parser.add_argument("jobs", nargs="+", type=Path, help="job directories (gt: runs/gt/<name>, matched to data/single-view-gt/<name>)")
    parser.add_argument("--references", type=Path, default=Path("data/single-view-gt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--side", type=int, default=384)
    parser.add_argument("--depth-model", default="moge2-vitl")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {}
    for jobDir in args.jobs:
        if args.mode == "gt":
            report[jobDir.name], sheet = evaluateGroundTruth(args.references / jobDir.name, jobDir, args.side)
        else:
            report[jobDir.name], sheet = evaluatePhoto(jobDir, args.depth_model)
        cv2.imwrite(str(args.output / f"{jobDir.name}-normals.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(json.dumps({jobDir.name: {name: {k: v for k, v in entry.items() if k != "views"} for name, entry in report[jobDir.name].items()}}, indent=1))
    (args.output / f"{args.mode}-normals.json").write_text(json.dumps(report, indent=1))
