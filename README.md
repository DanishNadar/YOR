# YOR — Your Only Reconstruction

YOR turns photos and videos into 3D geometry and records where every part of the result came from. It has a Python reconstruction core and CLI, a FastAPI backend with a job worker, a Next.js web studio and an Expo mobile app.

Every vertex is labelled as one of: triangulated, multi-view estimated, monocular estimated, fiducial-constrained, generative, interpolated, extrapolated or repair-generated. Each vertex also carries a confidence value, so measured geometry is never confused with hallucinated geometry.

What runs, what is untested and what is blocked is listed in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). Model and dependency licenses are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Modes

| Mode | Input | Pipeline |
|---|---|---|
| `single-view` | 1 object photo | TripoSR image-to-mesh. Unseen sides are labelled `GENERATIVE`. A MoGe-2 size estimate is labelled uncalibrated. |
| `scene` | 1 scene photo | MoGe-2 metric-estimated point map and mesh (visible surfaces only) |
| `multi-image` | ≥2 photos | Anomaly scoring → keyframe utility → COLMAP SfM → geometry-conditioned anomalies → AprilTag scale → regional weights → CPU dense stereo → weighted TSDF → measured-only and completed meshes |
| `video` | video(s) | Timestamp sampling (native, 33.3, 50, 100, 200 ms, custom, adaptive; default 50 ms; never duplicates frames), then the multi-image chain |
| `face` | photos/video of a head | The multi-image chain with MediaPipe face masks, fiducial scale and a printable bust |
| `dynamic` | video with motion | Per-frame MoGe-2 geometry, optical flow, robust camera chaining and motion segmentation into a time-indexed sequence |
| `progressive` | new captures | Re-runs over all observations and fuses against the previous version |
| `auto` | anything | Recommends one of the above and explains why; the user can override |

## Quick start (local, no Docker)

Requirements: Python 3.10–3.12, Node 20+, and ffmpeg/ffprobe on PATH.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision   # or a CUDA wheel
pip install -e ".[geometry,face,ml,api,dev]"

python scripts/install_models.py          # pinned upstream sources and weights (TripoSR, MoGe-2, MediaPipe)
python scripts/download_test_data.py      # SceauxCastle images and the synthetic orbit/dynamic videos

yor plan -i data/datasets/SceauxCastle/images
yor reconstruct -i data/datasets/SceauxCastle/images --mode multi-image --profile fast --output runs --job-id sceaux
```

Run the API (SQLite and an in-process worker by default):

```bash
cd services/api
uvicorn app.main:app --port 8000
```

Run the web studio:

```bash
cd packages/shared && npm install
cd ../../apps/web && npm install
cp .env.example .env.local        # NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev                        # or: npx next build && npx next start
```

Run the mobile app (Expo):

```bash
cd apps/mobile && npm install
npx expo start                     # set the server URL on the login screen (Android emulator: http://10.0.2.2:8000)
```

## Full stack with Docker

```bash
cp .env.example .env               # set YOR_JWTSECRET, POSTGRES_PASSWORD, MINIO_ROOT_PASSWORD
docker compose up --build          # postgres, redis, minio, api (runs alembic), CPU worker, web on :3000
docker compose --profile gpu up --build worker-gpu   # optional CUDA worker
```

## Tests

```bash
pytest                              # unit + API integration (model inference excluded)
pytest -m model                     # real-model smoke tests and the dynamic pipeline test (needs installed weights)
pytest tests/integration/test_pipelines.py -m "integration and not model"   # video pipeline on the synthetic orbit
cd apps/web && npx tsc --noEmit && npx next build
cd apps/mobile && npx tsc --noEmit && npx expo export --platform android
```

## Research CLI

```bash
yor benchmark --config configs/experiments/frame-count.yaml       # sampling interval vs accuracy against ground truth
yor ablate --config configs/experiments/anomaly-fusion.yaml       # anomaly weighting under injected blur
yor train-temporal --train a.mp4 --train b.mp4 --eval c.mp4       # GRU temporal anomaly model + ROC-AUC vs Mahalanobis
yor markers --ids 0,1,2,3 --size-mm 30 --output markers           # printable AprilTag board
yor export-archive runs/sceaux sceaux.yor
```

## Documentation

- [docs/architecture.md](docs/architecture.md): components, data flow, job lifecycle
- [docs/mathematics.md](docs/mathematics.md): fusion, anomaly, selection, GIY proxy and scale formulas
- [docs/models.md](docs/models.md): model registry, adapters, installation, blocked models
- [docs/api.md](docs/api.md): REST endpoints and upload protocol
- [docs/deployment.md](docs/deployment.md): Docker, Vercel, security settings
- [docs/mobile-builds.md](docs/mobile-builds.md): Expo / EAS builds
- [docs/research-methodology.md](docs/research-methodology.md): experiments, metrics, current results
- [docs/troubleshooting.md](docs/troubleshooting.md)
- [docs/handoff.md](docs/handoff.md): state of the project and next steps

## Privacy

- Private facial images are never sent to external services, and user data is never used for training without explicit consent. Consent is off by default and can be changed in Settings.
- Facial processing is for geometric reconstruction, not identity recognition.
- Deleting an account removes its projects, observations and artifacts.
