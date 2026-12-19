from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from yor.evaluation.critic import CriticInputs, critique
from yor.reconstruction.texture import BakeSettings, FrameSplit, PhotoCamera, TexelSet, diffusePhotoColours, shadeTexels

# Generator against critic. The bake's knobs (how squarely the photo must see a texel, how much borrowed detail each class
# gets, where the back-of-head hair starts, how far class borders blend) are searched one at a time; after every bake the
# critic retrains its discriminator on the new renders, so each round is judged by a critic fitted against it. The search
# keeps the best-scoring bake and stops at the threshold or the round budget, whichever comes first.

# Ordered by how much each knob moved the critic in the first runs: unseen patches were flatter than the photo's, so the
# band and strength of borrowed detail come first. The band stops at 0.008: the critic's patches cannot see structure larger than
# themselves, and at 0.016 the search won by tiling blotches over neck and hair that its features scored as photo-like
searchSpace = [
    ("detailScale", [0.008, 0.002]),
    ("detailGain", [(1.5, None, None), (0.5, None, None)]),
    ("detailGain", [(None, 1.5, None), (None, 0.5, None)]),
    ("detailGain", [(None, None, 1.5), (None, None, 0.5)]),
    ("facing", [(0.3, 0.65), (0.1, 0.45)]),
    ("hairDepth", [0.45, 0.65]),
    ("labelFacing", [0.15, 0.3]),
    ("coreFraction", [0.003, 0.012]),
    ("blendRounds", [20, 150]),
]
fillKnobs = {"hairDepth", "labelFacing", "coreFraction", "blendRounds"}


def candidate(settings: BakeSettings, knob: str, value) -> BakeSettings:
    if knob == "facing":
        return replace(settings, facingLow=value[0], facingHigh=value[1])
    if knob == "detailGain":
        return replace(settings, detailGain=tuple(current if new is None else new for current, new in zip(settings.detailGain, value)))
    return replace(settings, **{knob: value})


def adversarialBake(texels: TexelSet, positions: np.ndarray, faces: np.ndarray, provenance: np.ndarray | None, colours: np.ndarray | None, camera: PhotoCamera,
                    frames: FrameSplit | None, classes: np.ndarray, threshold: float = 0.75, maxRounds: int = 12, criticSide: int = 512, seed: int = 0,
                    start: BakeSettings | None = None, progress=None, minGain: float = 0.005) -> tuple:
    fills: dict = {}

    def bake(settings: BakeSettings):
        key = tuple(getattr(settings, k) for k in sorted(fillKnobs))
        if key not in fills:
            filled, info = diffusePhotoColours(positions, faces, provenance, camera, frames, classes, colours, settings=settings)
            fills[key] = (filled, info, info.pop("vertexGroups"))
        filled, info, groups = fills[key]
        detailInfo: dict = {}
        baked = shadeTexels(texels, filled, provenance, camera, frames=frames, vertexGroups=groups, classes=classes, detailInfo=detailInfo, settings=settings)
        inputs = CriticInputs(positions[baked.vertexMap], baked.faces, baked.uvs, baked.image, groups[baked.vertexMap], camera.image, camera.mask, classes, camera,
                              frames.frameVertices[baked.vertexMap] if frames is not None else None, frames.frameMask if frames is not None else None)
        report = critique(inputs, side=criticSide, threshold=threshold, seed=seed)
        return baked, groups, info, detailInfo, report

    settings = start or BakeSettings()
    started = time.perf_counter()
    best = (settings, *bake(settings))
    history = [{"round": 0, "settings": settings.asDict(), "score": best[-1]["score"], "components": best[-1]["components"], "accepted": True}]
    rounds = 0
    for knob, values in searchSpace:
        if best[-1]["passed"] or rounds >= maxRounds:
            break
        for value in values:
            if rounds >= maxRounds:
                break
            trial = candidate(best[0], knob, value)
            rounds += 1
            result = (trial, *bake(trial))
            # The critic's patches are resampled each round, which moves its score by about 0.005 on an unchanged bake
            accepted = result[-1]["score"] > best[-1]["score"] + minGain
            history.append({"round": rounds, "knob": knob, "settings": trial.asDict(), "score": result[-1]["score"], "components": result[-1]["components"], "accepted": accepted})
            if progress:
                progress(rounds, maxRounds, result[-1]["score"], best[-1]["score"])
            if accepted:
                best = result
                break
    settings, baked, groups, info, detailInfo, report = best
    summary = {"threshold": threshold, "passed": bool(report["passed"]), "score": report["score"], "rounds": rounds, "seconds": round(time.perf_counter() - started, 1),
               "settings": settings.asDict(), "history": history, "report": report}
    return baked, groups, info, detailInfo, summary
