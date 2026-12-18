# Fetches public test data into data/datasets and renders the synthetic fixtures; datasets keep their own licenses
import argparse
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

repoRoot = Path(__file__).resolve().parents[1]
datasetsRoot = repoRoot / "data" / "datasets"

sceauxImages = [f"100_{n}.JPG" for n in range(7100, 7111)]
sceauxBase = "https://raw.githubusercontent.com/openMVG/ImageDataset_SceauxCastle/master/images/"


def download(url: str, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, open(temporary, "wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    temporary.replace(target)
    print(f"downloaded {target.relative_to(repoRoot)} ({target.stat().st_size} bytes, sha256 {hashlib.sha256(target.read_bytes()).hexdigest()[:16]})")


def sceauxCastle() -> None:
    # © Pierre Moulon, openMVG ImageDataset_SceauxCastle; see the repository for its terms
    for name in sceauxImages:
        download(sceauxBase + name, datasetsRoot / "SceauxCastle" / "images" / name)
    download("https://raw.githubusercontent.com/openMVG/ImageDataset_SceauxCastle/master/Readme.txt", datasetsRoot / "SceauxCastle" / "Readme.txt")


def headScan() -> None:
    # "Infinite, 3D Head Scan" by Lee Perry-Smith, CC-BY 3.0 (ir-ltd.net), as shipped in the three.js examples
    base = "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/LeePerrySmith/"
    for name in ("LeePerrySmith.glb", "Map-COL.jpg", "LeePerrySmith_License.txt"):
        download(base + name, datasetsRoot / "LeePerrySmith" / name)


def synthetic() -> None:
    renderer = str(repoRoot / "scripts" / "render_synthetic_video.py")
    if not (repoRoot / "data" / "synthetic" / "orbit" / "orbit.mp4").exists():
        subprocess.run([sys.executable, renderer], check=True, cwd=repoRoot)
    if not (repoRoot / "data" / "synthetic" / "dynamic" / "dynamic.mp4").exists():
        subprocess.run([sys.executable, renderer, "--dynamic"], check=True, cwd=repoRoot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["sceaux", "head", "synthetic"], default=None)
    args = parser.parse_args()
    if args.only in (None, "sceaux"):
        sceauxCastle()
    if args.only in (None, "head"):
        headScan()
    if args.only in (None, "synthetic"):
        synthetic()
