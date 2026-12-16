# Builds the Vercel Sandbox snapshot that runs YOR reconstruction jobs: Python 3.12, CPU torch, the yor package, ffmpeg and model weights.
# Run from the repo root after `cd services/api && vercel env pull` (needs VERCEL_OIDC_TOKEN for the yor-api project):
#   .venv/Scripts/python.exe scripts/build_worker_snapshot.py [--smoke-image path/to/object.png]
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv
from vercel.sandbox import SandboxResources
from vercel.sandbox.sync import create_sandbox

repoRoot = Path(__file__).resolve().parents[1]
home = ""
workerEnv: dict[str, str] = {}


# Paths the job runner uses too; they live under the sandbox user's home directory
def configureHome(detected: str) -> None:
    global home
    home = detected
    workerEnv.update({"YOR_MODEL_DIR": f"{home}/models", "YOR_THIRD_PARTY_DIR": f"{home}/third_party", "PATH": f"{home}/bin:{home}/venv/bin:{home}/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})


def codeArchive() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for relative in ("pyproject.toml", "yor", "scripts/install_models.py"):
            archive.add(repoRoot / relative, arcname=relative, filter=lambda info: None if "__pycache__" in info.name else info)
    return buffer.getvalue()


def step(box, title: str, script: str, sudo: bool = False) -> str:
    print(f"\n== {title}", flush=True)
    started = time.monotonic()
    result = box.run_command("bash", ["-lc", f"set -euo pipefail; {script}"], env=workerEnv, sudo=sudo, capture_output=True)
    output = (result.stdout or b"").decode(errors="replace") + (result.stderr or b"").decode(errors="replace")
    print("\n".join(output.strip().splitlines()[-25:]), flush=True)
    print(f"-- exit {result.returncode} in {time.monotonic() - started:.0f} s", flush=True)
    if result.returncode != 0:
        raise SystemExit(f"step failed: {title}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-image", type=Path, default=repoRoot / "runs/chair-fab/observations/original/chair.png")
    parser.add_argument("--keep", action="store_true", help="leave the build sandbox running for inspection")
    args = parser.parse_args()
    load_dotenv(repoRoot / "services/api/.env.local")

    # Not persistent: only the explicit snapshot below should be kept, not an automatic one when the build stops
    box = create_sandbox(resources=SandboxResources(vcpus=4, memory=8192), execution_time_limit=timedelta(minutes=45), persistent=False)
    print(f"build sandbox {box.name}", flush=True)
    try:
        configureHome(box.run_command("bash", ["-lc", "echo $HOME"], capture_output=True).stdout.decode().strip())
        step(box, "environment", "uname -m; whoami; echo $HOME; command -v uv; nproc; free -m | head -2; df -h . | tail -1")
        box.fs.write_bytes(f"{home}/code.tar.gz", codeArchive())
        step(box, "unpack code", f"mkdir -p {home}/code && tar -xzf {home}/code.tar.gz -C {home}/code && ls {home}/code")
        step(box, "system libraries and ffmpeg", "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq --no-install-recommends libgl1 libegl1 libgomp1 libglib2.0-0 libx11-6 libxext6 libxrender1 libsm6 libxi6 libxxf86vm1 libxfixes3 ffmpeg >/dev/null && ffprobe -version | head -1", sudo=True)
        step(box, "python 3.12", f"uv venv {home}/venv -p 3.12 -q && {home}/venv/bin/python -V")
        step(box, "torch (CPU)", f"uv pip install -q --python {home}/venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu && python -c 'import torch; print(torch.__version__)'")
        step(box, "yor and model libraries", f"uv pip install -q --python {home}/venv/bin/python '{home}/code[geometry,face,ml,api]' && python -c 'import cv2, open3d, pycolmap, mediapipe, trimesh; print(\"imports ok\")'")
        step(box, "model sources and weights", f"cd {home}/code && python scripts/install_models.py")
        if args.smoke_image.exists():
            box.fs.write_bytes(f"{home}/smoke/{args.smoke_image.name}", args.smoke_image.read_bytes())
            # Real inference warms every runtime download (rembg, Hugging Face configs) into the snapshot and proves the models run here
            step(box, "smoke: single-view (TripoSR)", f"cd {home} && yor reconstruct -i smoke/{args.smoke_image.name} --mode single-view --profile fast --output {home}/smoke-runs --job-id smoke-object && ls {home}/smoke-runs/smoke-object")
            step(box, "smoke: scene (MoGe-2)", f"cd {home} && yor reconstruct -i smoke/{args.smoke_image.name} --mode scene --profile fast --output {home}/smoke-runs --job-id smoke-scene && ls {home}/smoke-runs/smoke-scene")
        capabilities = step(box, "capabilities", "python -c \"import json, importlib.util; from yor.models.registry import availability, cudaAvailable, modelSpecs; print('CAPS=' + json.dumps({'models': {m: {'available': a['available'], 'blockedReasons': a['blockedReasons']} for m, a in ((m, availability(s)) for m, s in modelSpecs.items())}, 'cuda': cudaAvailable(), 'modules': {n: importlib.util.find_spec(n) is not None for n in ('torch', 'pycolmap', 'open3d', 'mediapipe', 'cv2')}, 'ffmpeg': True}))\"")
        caps = json.loads(next(line for line in capabilities.splitlines() if line.startswith("CAPS="))[5:])
        step(box, "clean build leftovers", f"rm -rf {home}/code.tar.gz {home}/smoke-runs ~/.cache/uv && du -sh {home} 2>/dev/null | tail -1")
        print("\n== snapshot", flush=True)
        snapshot = box.snapshot(expiration=0)
        result = {"snapshotId": snapshot.id, "home": home, "capabilities": caps}
        (repoRoot / "runs").mkdir(exist_ok=True)
        (repoRoot / "runs/worker-snapshot.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    finally:
        if not args.keep:
            try:
                box.stop()
            except Exception as error:
                print(f"stop: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
