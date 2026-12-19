# Re-bakes a finished single-view run's texture with the generator-versus-critic search and writes the atlas, its fill groups,
# the search history and a contact sheet of the critic's verdict beside the run (nothing in the run is overwritten)
import argparse
import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np

from yor.core.representation import GeometryBundle
from yor.evaluation.critic import critique, critiqueSheet, inputsFromRun
from yor.models.registry import getAdapter
from yor.reconstruction.adversarial import adversarialBake
from yor.reconstruction.glasses import priorFrameVertices, ruleGlasses, splitFrameImages
from yor.reconstruction.texture import FrameSplit, PhotoCamera, prepareTexels

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--size", type=int, default=2048)
parser.add_argument("--rounds", type=int, default=12)
parser.add_argument("--threshold", type=float, default=0.75)
parser.add_argument("--texels", type=Path, help="pickled texel set to reuse")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

coarse = GeometryBundle.load(args.run / "meshes" / "coarse.npz")
projection = GeometryBundle.load(args.run / "meshes" / "raw.npz").metadata["textureProjection"]
image = cv2.cvtColor(cv2.imread(str(args.run / projection["image"])), cv2.COLOR_BGR2RGB)
mask = cv2.imread(str(args.run / projection["mask"]), cv2.IMREAD_GRAYSCALE) > 127
foreground = cv2.resize(mask.astype(np.uint8), image.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
camera = PhotoCamera(image, mask, np.asarray(projection["cameraPosition"], float), np.asarray(projection["cameraUp"], float), float(projection["fovyDegrees"]))

# Classes and frame from the current rules, so a rerun picks up rule changes made since the run
landmarks = getAdapter("mediapipe-face").run(image).landmarksPx
parsed = ruleGlasses(image, landmarks, foreground)
classes = parsed["classes"].astype(np.int16)
frames = None
if parsed["found"]:
    removed, frameColour = splitFrameImages(image, parsed["frame"])
    built = coarse.get("glassesFrame")
    frameVertices = built.astype(bool) if built is not None else priorFrameVertices(coarse.positions, coarse.faces, camera, parsed["glasses"] > 0.5, parsed["frame"])[0]
    frames = FrameSplit(removed, frameColour, frameVertices, parsed["frame"])
    cv2.imwrite(str(args.output / "glasses_frame.png"), parsed["frame"].astype(np.uint8) * 255)
cv2.imwrite(str(args.output / "face_classes.png"), (classes + 1).astype(np.uint8))

started = time.perf_counter()
if args.texels and args.texels.exists():
    texels = pickle.loads(args.texels.read_bytes())
else:
    texels = prepareTexels(coarse.positions, coarse.faces, args.size)
    if args.texels:
        args.texels.write_bytes(pickle.dumps(texels))
print("atlas", round(time.perf_counter() - started, 1), "s")

log = lambda done, total, score, best: print(f"round {done}/{total}: {score:.4f} (best {best:.4f})", flush=True)
baked, groups, info, detailInfo, summary = adversarialBake(texels, coarse.positions, coarse.faces, coarse.get("provenance"), coarse.get("colors"), camera, frames, classes,
                                                           threshold=args.threshold, maxRounds=args.rounds, progress=log)
np.savez_compressed(args.output / "texture_atlas.npz", vertexMap=baked.vertexMap, faces=baked.faces, uvs=baked.uvs, image=baked.image)
np.save(args.output / "coarse_groups.npy", groups)
(args.output / "adversarial.json").write_text(json.dumps(summary, indent=1, default=float))

# Final verdict at the full critic size, with the sheet of the patches it still flags
inputs = inputsFromRun(args.run, args.output / "texture_atlas.npz", args.output / "coarse_groups.npy")
inputs.classes = classes
if frames is not None:
    inputs.frameMask = parsed["frame"]
report = critique(inputs, threshold=args.threshold, keepViews=True)
cv2.imwrite(str(args.output / "critic_sheet.jpg"), cv2.cvtColor(critiqueSheet(report), cv2.COLOR_RGB2BGR))
final = {k: v for k, v in report.items() if not k.startswith("_")}
(args.output / "critic.json").write_text(json.dumps(final, indent=1, default=float))
print(json.dumps({"search": {k: v for k, v in summary.items() if k not in ("history", "report")}, "final": final}, indent=1, default=float))
