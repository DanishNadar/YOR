from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from yor.reconstruction.texture import PhotoCamera, fillGroups, sampleImage

# Adversarial critic for single-photo reconstructions. Nothing is known about the unseen side, so it cannot be scored against
# a reference; instead a discriminator is trained, fresh on every call, to tell patches of the photo from patches of the model
# rendered from new viewpoints (a classifier two-sample test, Lopez-Paz and Oquab 2017). Where it cannot beat chance, the
# invented surface has the photo's statistics. The input view is scored against the photo itself: colour, face landmarks
# (local MediaPipe, no identity) and, with eyeglasses, the frame's outline. Nothing is stored and nothing leaves the machine.


@dataclass
class CriticInputs:
    positions: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    texture: np.ndarray
    vertexGroups: np.ndarray
    photo: np.ndarray
    photoMask: np.ndarray
    classes: np.ndarray
    camera: PhotoCamera
    frameVertices: np.ndarray | None = None
    frameMask: np.ndarray | None = None


weights = {"novelRealism": 0.4, "landmarks": 0.2, "inputColour": 0.2, "glasses": 0.1, "novelFaces": 0.1}


def viewCamera(camera: PhotoCamera, side: int, azimuth: float = 0.0, elevation: float = 0.0) -> PhotoCamera:
    from yor.reconstruction.glasses import orbitCamera

    base = PhotoCamera(np.zeros((side, side, 3), np.uint8), np.ones((side, side), bool), camera.position, camera.up, camera.fovyDegrees)
    return orbitCamera(base, azimuth, elevation) if azimuth or elevation else base


featureNames = ["lightness", "redGreen", "blueYellow", "lightnessSpread", "redGreenSpread", "blueYellowSpread", "edgeStrength", "edgeSpread", "fineDetail", "laplacian", "strandCoherence"]


# Textured render at twice the size, area-averaged down like the photo is, so the critic does not learn the aliasing
def renderView(inputs: CriticInputs, camera: PhotoCamera, side: int) -> dict:
    large = PhotoCamera(np.zeros((2 * side, 2 * side, 3), np.uint8), np.ones((2 * side, 2 * side), bool), camera.position, camera.up, camera.fovyDegrees)
    fine = renderAt(inputs, large, 2 * side)
    colour = cv2.resize(fine["colour"] * fine["hit"][..., None], (side, side), interpolation=cv2.INTER_AREA)
    coverage = cv2.resize(fine["hit"].astype(np.float32), (side, side), interpolation=cv2.INTER_AREA)
    view = renderAt(inputs, camera, side)
    view["colour"] = np.where(view["hit"][..., None], colour / np.maximum(coverage, 1e-3)[..., None], 0)
    return view


def renderAt(inputs: CriticInputs, camera: PhotoCamera, side: int) -> dict:
    hit, triangles, barycentrics, distance = camera.cast(inputs.positions, inputs.faces, side)
    uv = np.einsum("hwk,hwkc->hwc", barycentrics, inputs.uvs[inputs.faces[triangles]])
    size = inputs.texture.shape[0]
    colour = sampleImage(inputs.texture.astype(np.float32), (uv[..., 0] * size).ravel(), ((1 - uv[..., 1]) * size).ravel()).reshape(side, side, 3)
    right, up, forward = camera.axes()
    focal = (side / 2) / np.tan(np.radians(camera.fovyDegrees) / 2)
    grid = (np.arange(side) + 0.5 - side / 2) / focal
    gx, gy = np.meshgrid(grid, grid)
    directions = forward + gx[..., None] * right - gy[..., None] * up
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    points = camera.position + np.nan_to_num(distance)[..., None] * directions
    return {"colour": np.where(hit[..., None], colour, 0), "hit": hit, "triangles": triangles, "barycentrics": barycentrics, "points": points}


def labImage(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.stack([lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128], axis=-1)


# Per-pixel texture statistics box-filtered over a patch, read at patch centres: colour mean and spread, gradient energy,
# fine (high-pass) energy, Laplacian response, and the structure tensor's coherence (strands and weave are coherent, blotches not)
def patchFeatures(rgb: np.ndarray, centres: np.ndarray, half: int) -> np.ndarray:
    lab = labImage(rgb)
    size = (2 * half + 1, 2 * half + 1)
    box = lambda image: cv2.boxFilter(image, -1, size)
    luminance = lab[..., 0]
    gx, gy = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    fine = luminance - cv2.GaussianBlur(luminance, (0, 0), 1.5)
    laplacian = np.abs(cv2.Laplacian(luminance, cv2.CV_32F))
    jxx, jyy, jxy = box(gx * gx), box(gy * gy), box(gx * gy)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-6)
    maps = [box(lab[..., c]) for c in range(3)]
    maps += [np.sqrt(np.maximum(box(lab[..., c] ** 2) - box(lab[..., c]) ** 2, 0)) for c in range(3)]
    maps += [box(magnitude), np.sqrt(np.maximum(box(magnitude ** 2) - box(magnitude) ** 2, 0)), np.sqrt(box(fine ** 2)), box(laplacian), coherence]
    rows, columns = centres[:, 0], centres[:, 1]
    return np.stack([m[rows, columns] for m in maps], axis=1)


def patchCentres(mask: np.ndarray, half: int, count: int, rng: np.random.Generator) -> np.ndarray:
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2 * half + 1, 2 * half + 1), np.uint8)).astype(bool)
    rows, columns = np.nonzero(inner)
    if not len(rows):
        return np.zeros((0, 2), int)
    pick = rng.choice(len(rows), min(count, len(rows)), replace=False)
    return np.stack([rows[pick], columns[pick]], axis=1)


# Out-of-fold discriminator: AUC near 0.5 means the model's patches pass for the photo's; also each fake patch's fake-probability
def discriminate(real: np.ndarray, fake: np.ndarray, folds: int = 5, seed: int = 0) -> tuple[float, np.ndarray]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features = np.concatenate([real, fake])
    labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    probability = np.zeros(len(labels))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(features, labels):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        model.fit(features[train], labels[train])
        probability[test] = model.predict_proba(features[test])[:, 1]
    return float(roc_auc_score(labels, probability)), probability[len(real):]


def pixelGroups(inputs: CriticInputs, view: dict) -> np.ndarray:
    corners = inputs.faces[view["triangles"]]
    votes = np.zeros(view["hit"].shape + (len(fillGroups),))
    for corner in range(3):
        votes += view["barycentrics"][..., corner:corner + 1] * np.eye(len(fillGroups))[inputs.vertexGroups[corners[..., corner]]]
    groups = votes.argmax(-1)
    groups[~view["hit"]] = -1
    if inputs.frameVertices is not None:
        onFrame = (inputs.frameVertices[corners].astype(float) * view["barycentrics"]).sum(-1) > 0.5
        groups[onFrame & view["hit"]] = -1
    return groups


def photoGroups(classes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    groups = np.full(classes.shape, -1)
    for index, ids in enumerate(fillGroups.values()):
        groups[np.isin(classes, ids)] = index
    groups[(classes < 0) & mask] = list(fillGroups).index("cloth")
    groups[~mask] = -1
    return groups


def critique(inputs: CriticInputs, side: int = 768, azimuths: tuple = (-150, -110, -70, -35, 35, 70, 110, 150, 180), elevation: float = 10.0,
             patchFraction: float = 0.016, perGroup: int = 400, threshold: float = 0.75, seed: int = 0, keepViews: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    half = max(4, int(round(patchFraction * side)))
    photo = cv2.resize(inputs.photo, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
    photoMask = cv2.resize(inputs.photoMask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST).astype(bool)
    classes = cv2.resize(inputs.classes.astype(np.int16), (side, side), interpolation=cv2.INTER_NEAREST)
    realGroups = photoGroups(classes, photoMask)
    front = viewCamera(inputs.camera, side)
    frontView = renderView(inputs, front, side)
    _, _, _, photoDistance = front.cast(inputs.positions, inputs.faces, side)
    report: dict = {"side": side, "patchPx": 2 * half + 1, "azimuths": list(azimuths), "elevation": elevation, "components": {}}

    # Input view against the photo: colour inside each group, and where MediaPipe puts the face on the render versus the photo
    both = cv2.erode((frontView["hit"] & photoMask).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    difference = np.linalg.norm(labImage(frontView["colour"]) - labImage(photo), axis=-1)
    report["inputDeltaE"] = {name: round(float(np.median(difference[both & (realGroups == index)])), 2) for index, name in enumerate(fillGroups) if (both & (realGroups == index)).sum() > 100}
    report["components"]["inputColour"] = float(np.exp(-np.median(difference[both]) / 10))
    landmarker = faceLandmarker()
    if landmarker is not None:
        photoFace = landmarker.run(np.ascontiguousarray(photo.astype(np.uint8)))
        renderFace = landmarker.run(np.ascontiguousarray(np.where(frontView["hit"][..., None], frontView["colour"], 128).astype(np.uint8)))
        if photoFace is not None:
            if renderFace is not None:
                interocular = float(np.linalg.norm(photoFace.landmarksPx[33] - photoFace.landmarksPx[263]))
                error = float(np.linalg.norm(renderFace.landmarksPx - photoFace.landmarksPx, axis=1).mean() / interocular)
                report["landmarkError"] = round(error, 4)
                report["components"]["landmarks"] = float(np.exp(-error / 0.08))
            else:
                report["landmarkError"] = None
                report["components"]["landmarks"] = 0.0

    # Eyeglasses: the model's frame seen from the photo's camera should cover the photo's frame, no larger and no smaller
    if inputs.frameVertices is not None and inputs.frameMask is not None and inputs.frameVertices.any():
        corners = inputs.faces[frontView["triangles"]]
        modelFrame = frontView["hit"] & ((inputs.frameVertices[corners].astype(float) * frontView["barycentrics"]).sum(-1) > 0.5)
        photoFrame = cv2.resize(inputs.frameMask.astype(np.uint8), (side, side), interpolation=cv2.INTER_AREA) > 0
        grow = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        iou = float((grow(modelFrame) & grow(photoFrame)).sum() / max((grow(modelFrame) | grow(photoFrame)).sum(), 1))
        report["glasses"] = {"iou": round(iou, 3), "areaRatio": round(float(modelFrame.sum() / max(photoFrame.sum(), 1)), 3)}
        report["components"]["glasses"] = iou

    # New views: the discriminator sees only surface the photo did not (a texel the photo saw is the photo, trivially real)
    fakeFeatures = {index: [] for index in range(len(fillGroups))}
    fakeWhere = {index: [] for index in range(len(fillGroups))}
    faces = 0
    views = []
    for azimuth in azimuths:
        camera = viewCamera(inputs.camera, side, azimuth, elevation)
        view = renderView(inputs, camera, side)
        x, y, depth = front.project(view["points"].reshape(-1, 3))
        ok = np.isfinite(x) & np.isfinite(y)
        seenDistance = sampleImage(np.nan_to_num(photoDistance, nan=-1).astype(np.float32), np.where(ok, x, -1), np.where(ok, y, -1)).reshape(side, side)
        actual = np.linalg.norm(view["points"] - front.position, axis=-1)
        seen = (seenDistance > 0) & (np.abs(seenDistance - actual) < 0.01 * actual)
        groups = pixelGroups(inputs, view)
        groups[seen] = -1
        if abs(azimuth) <= 40 and landmarker is not None:
            faces += landmarker.run(np.ascontiguousarray(np.where(view["hit"][..., None], view["colour"], 128).astype(np.uint8))) is not None
        for index in range(len(fillGroups)):
            centres = patchCentres(groups == index, half, perGroup, rng)
            if len(centres):
                fakeFeatures[index].append(patchFeatures(view["colour"], centres, half))
                fakeWhere[index].append(np.c_[np.full(len(centres), len(views)), centres])
        views.append({"azimuth": azimuth, "colour": view["colour"].astype(np.uint8) if keepViews else None, "hit": view["hit"] if keepViews else None})
    frontal = sum(abs(a) <= 40 for a in azimuths)
    if landmarker is not None and frontal:
        report["novelFacesFound"] = f"{faces}/{frontal}"
        report["components"]["novelFaces"] = faces / frontal

    report["groups"], realism, counts = {}, [], []
    heat = []
    for index, name in enumerate(fillGroups):
        realCentres = patchCentres(realGroups == index, half, perGroup, rng)
        fake = np.concatenate(fakeFeatures[index]) if fakeFeatures[index] else np.zeros((0, len(featureNames)))
        if len(realCentres) < 30 or len(fake) < 30:
            report["groups"][name] = {"applied": False, "realPatches": int(len(realCentres)), "fakePatches": int(len(fake))}
            continue
        real = patchFeatures(photo, realCentres, half)
        if len(fake) > perGroup:
            keep = rng.choice(len(fake), perGroup, replace=False)
            fake, where = fake[keep], np.concatenate(fakeWhere[index])[keep]
        else:
            where = np.concatenate(fakeWhere[index])
        auc, fakeProbability = discriminate(real, fake, seed=seed)
        # A linear discriminator on clean statistics wins outright long before the surface looks wrong to a person, which leaves
        # nothing to optimise; the standardised gap between feature means and spreads keeps falling as the model gets closer
        spread = np.maximum(real.std(0), 1e-6)
        meanGap = (fake.mean(0) - real.mean(0)) / spread
        spreadGap = np.log(np.maximum(fake.std(0), 1e-6) / spread)
        gap = float(np.mean(np.abs(meanGap)) + 0.5 * np.mean(np.abs(spreadGap)))
        score = 0.5 * (1 - min(1.0, max(0.0, 2 * auc - 1))) + 0.5 * float(np.exp(-gap))
        worst = np.argsort(-np.abs(meanGap))[:3]
        report["groups"][name] = {"applied": True, "auc": round(auc, 3), "featureGap": round(gap, 3), "realism": round(score, 3), "realPatches": int(len(real)), "fakePatches": int(len(fake)),
                                  "mostDifferent": {featureNames[i]: round(float(meanGap[i]), 2) for i in worst},
                                  "meanGaps": dict(zip(featureNames, np.round(meanGap, 2).tolist())), "spreadGaps": dict(zip(featureNames, np.round(spreadGap, 2).tolist()))}
        realism.append(score)
        counts.append(len(fake))
        heat.append(np.c_[where, fakeProbability, np.full(len(where), index)])
    if realism:
        report["components"]["novelRealism"] = float(np.average(realism, weights=counts))
    available = {k: v for k, v in report["components"].items() if k in weights}
    report["score"] = round(sum(weights[k] * v for k, v in available.items()) / sum(weights[k] for k in available), 4) if available else 0.0
    report["components"] = {k: round(v, 4) for k, v in report["components"].items()}
    report["threshold"] = threshold
    report["passed"] = report["score"] >= threshold
    if keepViews:
        report["_views"] = views
        report["_heat"] = np.concatenate(heat) if heat else np.zeros((0, 5))
        report["_half"] = half
    return report


def faceLandmarker():
    from yor.models.registry import availability, getAdapter, modelSpecs

    return getAdapter("mediapipe-face") if availability(modelSpecs["mediapipe-face"])["available"] else None


# Contact sheet: each new view with the discriminator's most confident fakes ringed (red) and its best-passing patches (green)
def critiqueSheet(report: dict, columns: int = 5) -> np.ndarray:
    views, heat, half = report["_views"], report["_heat"], report["_half"]
    tiles = []
    for index, view in enumerate(views):
        tile = np.where(view["hit"][..., None], view["colour"], 255).astype(np.uint8).copy()
        mine = heat[heat[:, 0] == index]
        for _, row, column, probability, _ in mine:
            if probability > 0.8 or probability < 0.2:
                colour = (220, 40, 40) if probability > 0.8 else (40, 180, 60)
                cv2.rectangle(tile, (int(column) - half, int(row) - half), (int(column) + half, int(row) + half), colour, 1)
        cv2.putText(tile, f"{view['azimuth']:+d} deg", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        tiles.append(tile)
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 255))
    return np.concatenate([np.concatenate(tiles[i:i + columns], 1) for i in range(0, len(tiles), columns)], 0)


# Critic inputs from a finished single-view run: the coarse surface, its baked atlas and fill groups, and the photo it came from
def inputsFromRun(runDir, atlasPath=None, groupsPath=None) -> CriticInputs:
    from pathlib import Path

    from yor.core.representation import GeometryBundle

    runDir = Path(runDir)
    coarse = GeometryBundle.load(runDir / "meshes" / "coarse.npz")
    atlas = np.load(atlasPath or runDir / "meshes" / "texture_atlas.npz")
    groups = np.load(groupsPath or runDir / "meshes" / "coarse_groups.npy")
    projection = GeometryBundle.load(runDir / "meshes" / "raw.npz").metadata["textureProjection"]
    photo = cv2.cvtColor(cv2.imread(str(runDir / projection["image"])), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(runDir / projection["mask"]), cv2.IMREAD_GRAYSCALE) > 127
    mask = cv2.resize(mask.astype(np.uint8), photo.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    classes = cv2.imread(str(runDir / "masks" / "face_classes.png"), cv2.IMREAD_GRAYSCALE).astype(np.int16) - 1
    camera = PhotoCamera(photo, mask, np.asarray(projection["cameraPosition"], float), np.asarray(projection["cameraUp"], float), float(projection["fovyDegrees"]))
    frame = coarse.get("glassesFrame")
    framePath = runDir / "masks" / "glasses_frame.png"
    vertexMap = atlas["vertexMap"]
    return CriticInputs(coarse.positions[vertexMap], atlas["faces"], atlas["uvs"], atlas["image"], groups[vertexMap], photo, mask, classes, camera,
                        frame.astype(bool)[vertexMap] if frame is not None else None, cv2.imread(str(framePath), cv2.IMREAD_GRAYSCALE) > 127 if framePath.exists() and frame is not None else None)
