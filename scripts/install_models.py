from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yor.models.registry import availability, modelDir, modelSpecs, thirdPartyDir  # noqa: E402


def cloneSource(spec) -> None:
    if spec.sourceRevision.startswith(("pip:", "binary")):
        return
    target = thirdPartyDir() / spec.sourceRepo.rstrip("/").split("/")[-1]
    if not target.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", spec.sourceRepo, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "fetch", "--depth", "1", "origin", spec.sourceRevision], check=False)
    subprocess.run(["git", "-C", str(target), "checkout", "-q", spec.sourceRevision], check=True)


def downloadWeights(spec) -> list[dict]:
    target = modelDir() / spec.modelId
    target.mkdir(parents=True, exist_ok=True)
    records = []
    if spec.weightsRepo:
        from huggingface_hub import hf_hub_download

        for filename in spec.weightsFiles:
            path = Path(hf_hub_download(spec.weightsRepo, filename, revision=spec.weightsRevision, local_dir=target))
            records.append({"file": filename, "bytes": path.stat().st_size})
    for filename, url in spec.extraUrls.items():
        path = target / filename
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        records.append({"file": filename, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (target / "installed.json").write_text(json.dumps({"modelId": spec.modelId, "weightsRepo": spec.weightsRepo, "revision": spec.weightsRevision, "license": spec.license, "files": records}, indent=2))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Install YOR model sources and weights at pinned revisions")
    parser.add_argument("models", nargs="*", help="model ids (default: commercially-usable CPU-capable models)")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for spec in modelSpecs.values():
            status = availability(spec)
            print(f"{spec.modelId:16} {spec.license:40} {'available' if status['available'] else '; '.join(status['blockedReasons'])}")
        return
    selected = args.models or [m for m, s in modelSpecs.items() if s.commercialUse and not s.requiresCuda and m not in {"openmvs"}]
    for modelId in selected:
        spec = modelSpecs[modelId]
        print(f"installing {modelId} ({spec.license}, ~{spec.sizeGb} GB)")
        cloneSource(spec)
        if spec.weightsFiles and modelId not in {"colmap", "openmvs"}:
            downloadWeights(spec)
    print(json.dumps({m: availability(modelSpecs[m])["available"] for m in selected}, indent=2))


if __name__ == "__main__":
    main()
