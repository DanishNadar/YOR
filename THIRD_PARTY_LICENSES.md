# Third-party licenses

YOR's own code is Apache-2.0 (`pyproject.toml`). Pretrained models and external tools keep their own licenses. Licenses for the code and weights below were checked against the upstream repository LICENSE files and the Hugging Face model cards on 2026-12-09. Exact revisions are pinned in `yor/models/registry.py`. Re-check a license whenever you change a pinned revision.

## Models and research code

| Component | Used for | Code license | Weights license | Commercial use | Enabled by default |
|---|---|---|---|---|---|
| TripoSR (VAST-AI-Research/TripoSR @107cefd, stabilityai/TripoSR @5b52193) | Mode A, one-shot object | MIT | MIT | yes | yes |
| TripoSG (VAST-AI-Research/TripoSG @fc5c409, VAST-AI/TripoSG @2c1c516) | 360-degree shape prior for high-fidelity single-view | MIT | MIT | yes | yes, in the high-fidelity and research profiles when installed |
| Face parsing (jonathandinu/face-parsing @a99b265, SegFormer-B5 on CelebAMask-HQ) | Eyeglasses frame and hair/skin/clothing classes for single-view texturing | SegFormer license | non-commercial research and education (CelebAMask-HQ terms) | **no** | no; needs `YOR_ALLOW_NONCOMMERCIAL=1` (texturing falls back to class-free fill) |
| MoGe / MoGe-2 (microsoft/MoGe @74fbce0; Ruicheng/moge-2-vits-normal, moge-2-vitl-normal) | Mode B scene; scale prior in mode A; dynamic mode | MIT | MIT | yes | yes |
| facebook/dino-vitb16 (loaded by TripoSR) | TripoSR image encoder | Apache-2.0 | Apache-2.0 | yes | yes |
| MediaPipe Face Landmarker (`face_landmarker.task`) | Mode E landmarks and masks | Apache-2.0 | Apache-2.0 | yes | yes |
| rembg + U²-Net (`u2net`) | Foreground matting for TripoSR | MIT (rembg) | Apache-2.0 (U²-Net) | yes | yes |
| COLMAP / pycolmap | SfM in modes C, D, E | BSD-3-Clause | n/a | yes | yes |
| OpenMVS | Optional dense MVS (binaries on PATH) | AGPL-3.0 | n/a | AGPL obligations apply if you distribute it or serve it over a network | only when the binaries are found |
| VGGT (facebookresearch/vggt @a288dd0, facebook/VGGT-1B) | Optional feed-forward multi-view | VGGT License | CC-BY-NC-4.0 | **no** | no; needs `YOR_ALLOW_NONCOMMERCIAL=1` |
| MonST3R (Junyi42/monst3r @574cc77) incl. DUSt3R/CroCo | Optional dynamic reconstruction | CC-BY-NC-SA-4.0 | CC-BY-NC-SA-4.0 | **no** | no; needs CUDA and `YOR_ALLOW_NONCOMMERCIAL=1` |
| InstantMesh (TencentARC/InstantMesh @08822c5) | Optional one-shot object | Apache-2.0 | Apache-2.0 | see the next two rows | no; needs CUDA |
| nvdiffrast (InstantMesh dependency) | Rasterisation | NVIDIA Source Code License (non-commercial) | n/a | **no** | — |
| Zero123++ v1.2 (sudo-ai/zero123plus-v1.2, InstantMesh stage 1) | Multi-view diffusion | **not verified in this pass** | **not verified in this pass** | check before enabling | — |

**Why the matting model is pinned.** rembg's current default model (BRIA RMBG-2.0) is CC-BY-NC. The TripoSR adapter therefore pins `u2net` explicitly.

**Non-commercial gating.** The model registry reports any `commercialUse=False` model as *blocked* unless `YOR_ALLOW_NONCOMMERCIAL=1` is set. The web Model Registry page and `yor models` show the reason.

## Major Python dependencies

| Package | License |
|---|---|
| PyTorch, torchvision | BSD-3-Clause |
| NumPy, SciPy, scikit-learn, scikit-image | BSD-3-Clause |
| opencv-python-headless | Apache-2.0 |
| Open3D | MIT |
| trimesh | MIT |
| manifold3d | Apache-2.0 |
| PyMCubes | BSD-3-Clause |
| pupil-apriltags | BSD-2-Clause (AprilTag 3: BSD-2-Clause) |
| transformers, huggingface_hub, diffusers, peft | Apache-2.0 |
| jaxtyping, typeguard | MIT |
| FastAPI, Starlette, Pydantic | MIT |
| SQLAlchemy, Alembic | MIT |
| Celery | BSD-3-Clause |
| redis-py | MIT |
| psycopg 3 | LGPL-3.0 (dynamically linked) |
| boto3 | Apache-2.0 |
| PyJWT | MIT |
| bcrypt | Apache-2.0 |
| typer | MIT |

## Major JavaScript dependencies

| Package | License |
|---|---|
| Next.js, React, React Native, Expo SDK | MIT |
| three.js, @react-three/fiber, @react-three/drei | MIT |
| TanStack Query | MIT |
| Tailwind CSS | MIT |
| openapi-fetch, openapi-typescript | MIT |

## Tools

| Tool | License |
|---|---|
| FFmpeg | LGPL-2.1+ / GPL depending on build; YOR calls the `ffmpeg`/`ffprobe` executables and does not link them |
| Blender | GPL-2.0+; not required, and not used by the shipped code paths |

## Test data

| Dataset | Source | Terms |
|---|---|---|
| SceauxCastle (11 images) | github.com/openMVG/ImageDataset_SceauxCastle | © 2012 Pierre Moulon; downloaded by `scripts/download_test_data.py` for local testing; not redistributed |
| "Infinite, 3D Head Scan" by Lee Perry-Smith (three.js examples copy) | github.com/mrdoob/three.js, `examples/models/gltf/LeePerrySmith` | CC-BY 3.0 (Infinite-Realities, ir-ltd.net); downloaded by `scripts/download_test_data.py`; used as single-view ground truth; not redistributed |
| Synthetic orbit / dynamic videos | Rendered locally by `scripts/render_synthetic_video.py` | generated; no third-party content |
