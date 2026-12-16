# Rebuilds geometry variants from cached study inputs with the current relief code, scores and renders them in minutes
import argparse
import json
from pathlib import Path

import cv2

from single_view_study import buildGeometry, depthBase, groundTruthMetrics, groundTruthImages, root, shadedRender, silhouetteIou, timed, views
from yor.core.representation import GeometryBundle

full = {"smooth": 2, "subdivisions": 2, "strength": 1.0, "model": "moge2-vitl", "resolution": 1536, "unseenSmooth": 10}
variants = {
    "full-b02": {**full, "band": 0.02},
    "full-b08": {**full, "band": 0.08},
    "full-b25": {**full, "band": 0.25},
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=root / "runs" / "study" / "single-view")
    parser.add_argument("--tag", required=True, help="name of this iteration, e.g. the code change being tested")
    parser.add_argument("--only", default="")
    parser.add_argument("--variants", default=",".join(variants))
    args = parser.parse_args()
    resultsPath = args.study / "iterations.json"
    results = json.loads(resultsPath.read_text()) if resultsPath.exists() else {}
    names = [p.parent.name for p in sorted(args.study.glob("*/results.json")) if not args.only or p.parent.name in args.only.split(",")]
    for name in names:
        record = json.loads((args.study / name / "results.json").read_text())
        folder = args.study / name / "r256"
        base = json.loads((folder / "base.json").read_text())
        raw = GeometryBundle.load(folder / "triposr.npz")
        foreground = cv2.imread(str(folder / "foreground.png"), cv2.IMREAD_GRAYSCALE) > 127
        depth = depthBase(name, Path(record["image"]), "moge2-vitl", 1600, args.study)
        referenceDir = root / "data" / "single-view-gt" / name if name in groundTruthImages else None
        renderDir = args.study / name / "iterations"
        renderDir.mkdir(exist_ok=True)
        for variant in args.variants.split(","):
            (_, mesh, info), cost = timed(lambda: buildGeometry(raw, base["frame"], foreground, depth, variants[variant]))
            info.update({"seconds": cost["seconds"], "silhouetteIou": silhouetteIou(mesh, foreground)})
            if referenceDir is not None:
                info["groundTruth"] = groundTruthMetrics(mesh, referenceDir)
            results.setdefault(args.tag, {}).setdefault(name, {})[variant] = info
            for view in ("front", "side45"):
                cv2.imwrite(str(renderDir / f"{args.tag}-{variant}-{view}.png"), shadedRender(mesh, views()[view]))
            truth = info.get("groundTruth")
            print(f"{args.tag} {name} {variant}: {info['seconds']:.1f}s " + (f"F@1% {truth['fScore@1%']:.3f} frontF {truth['frontFScore@1%']:.3f} frontNC {truth['frontNormalConsistency']:.3f}" if truth else f"IoU {info['silhouetteIou']:.3f}"), flush=True)
            resultsPath.write_text(json.dumps(results, indent=1))
