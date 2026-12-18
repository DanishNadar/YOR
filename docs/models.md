# Models

All models are declared in `yor/models/registry.py` as `ModelSpec` entries. Each entry records:

- the upstream repository and pinned commit
- the weights repository, revision and files
- license and commercial-use flag
- size and RAM/VRAM needs
- whether CUDA is required
- the adapter class

`availability(spec)` returns `available` together with explicit `blockedReasons`. The API, web Model Registry page and `yor models` all show this.

## Install

```bash
python scripts/install_models.py --list           # status of every model
python scripts/install_models.py                  # default set: commercially usable, CPU-capable
python scripts/install_models.py triposr moge2-vitl
YOR_ALLOW_NONCOMMERCIAL=1 python scripts/install_models.py vggt   # research only
```

Upstream sources are cloned at the pinned commit into `third_party/` (override with `YOR_THIRD_PARTY_DIR`). Weights go to `.models/<model-id>/` (override with `YOR_MODEL_DIR`).

## Adapters

Every adapter provides `load`, `preprocess`, `infer`, `postprocess`, `run`, `capabilities` and `healthcheck`. `getAdapter` caches loaded models per process, so a worker keeps weights resident between jobs.

| Model | Adapter | Provenance written | Notes |
|---|---|---|---|
| TripoSR | `adapters/triposr.py` | MONOCULAR_ESTIMATED for faces visible from the input view, GENERATIVE otherwise | Uses PyMCubes in place of the `torchmcubes` CUDA extension, and remaps ViT state-dict keys for current `transformers`. Matting is pinned to `u2net`. |
| TripoSG | `adapters/triposg.py` | GENERATIVE; vertices the input camera sees become MONOCULAR_ESTIMATED after registration | 1.5B rectified-flow DiT; full 360-degree shape. CPU float32: `diso` is stubbed, sampling stops at the latents and YOR decodes them coarse-to-fine with skimage marching cubes. Not cached between jobs (8 GB). Registered to TripoSR's frame, the photo's silhouette and the face landmarks. A prior whose silhouette IoU stays below 0.9 is rejected and TripoSR's shape is kept. |
| Face parsing (SegFormer-B5, CelebAMask-HQ) | `adapters/faceParsing.py` | n/a (texturing only) | Eyeglasses, hair, skin and clothing classes on a crop around the MediaPipe landmarks. Local only; no identity. Non-commercial weights. |
| MoGe-2 (ViT-S/L) | `adapters/moge.py` | MONOCULAR_ESTIMATED | Predicted metric scale is labelled *estimated, not calibrated*. |
| MediaPipe Face Landmarker | `adapters/mediapipeFace.py` | n/a (semantic prior) | 478 landmarks. z is relative, not metric. Used for masks and expression change, never for identity. |
| COLMAP (pycolmap) | `adapters/classical.py:ColmapAdapter` | TRIANGULATED (sparse) | CPU SIFT and incremental mapping. |
| OpenMVS | `adapters/classical.py:OpenMvsAdapter` | MULTIVIEW_ESTIMATED | Only when the binaries are on PATH. AGPL. |
| VGGT-1B | `adapters/vggt.py` | MULTIVIEW_ESTIMATED | Feed-forward poses, depth and confidence. Non-commercial weights. Unverified. |
| MonST3R | `adapters/monst3r.py` | MULTIVIEW_ESTIMATED + per-point `dynamic` | Global alignment with the upstream demo settings. Needs CUDA. Non-commercial. Unverified. |
| InstantMesh | `adapters/instantmesh.py` | GENERATIVE (entire mesh) | Zero123++ views plus the LRM. Needs CUDA and nvdiffrast. Unverified. |

## Adding a model

1. Verify the code and weights licenses from the upstream LICENSE and model card. Record them in `THIRD_PARTY_LICENSES.md`.
2. Add a `ModelSpec` with pinned commits.
3. Write an adapter that labels every output element with the correct `Provenance` and an honest `confidence`.
4. Add a smoke test under `tests/models/` with `pytestmark = pytest.mark.model`. It must skip when `availability()` reports the model blocked.
