# Genuine TripoSR inference smoke test on an upstream example image
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yor.models.adapters.triposr import TripoSrInput  # noqa: E402
from yor.models.registry import getAdapter  # noqa: E402
from yor.reconstruction.export import exportMesh  # noqa: E402

imagePath = Path(sys.argv[1] if len(sys.argv) > 1 else "third_party/TripoSR/examples/chair.png")
outputDir = Path(sys.argv[2] if len(sys.argv) > 2 else "data/work/triposr")
outputDir.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
adapter = getAdapter("triposr")
loadSeconds = time.perf_counter() - started
bundle, info = adapter.run(TripoSrInput(Image.open(imagePath), resolution=int(sys.argv[3]) if len(sys.argv) > 3 else 192))
info["prepared"].save(outputDir / "prepared.png")
bundle.metadata.pop("preparedImage", None)
paths = exportMesh(bundle, outputDir / imagePath.stem, ["glb", "obj", "ply", "stl"])
summary = {"loadSeconds": loadSeconds, **{k: v for k, v in info.items() if k.endswith("Seconds")}, "geometry": bundle.summary(), "exports": [str(p) for p in paths]}
(outputDir / "smoke.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
