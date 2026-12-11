# Handoff

This page is for whoever picks up YOR next. The per-feature status, with evidence, is in [IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md). This page covers what that table doesn't: where things stand overall, what to do first, and known traps.

## Where it stands (2026-12-09)

**Works end to end on a CPU-only Windows ARM64 laptop:**
- Modes A (TripoSR), B (MoGe-2), C (COLMAP + CPU dense stereo + TSDF), D (video), F (MoGe-2 dynamic), G (progressive) and H (auto plan).
- The FastAPI backend on SQLite with the in-process worker.
- The web studio, driven in a headless browser.
- The benchmark / ablation / temporal-training CLI.

**Built but never run on real infrastructure:**
- Postgres, Redis/Celery, S3/MinIO, Docker Compose and GitHub Actions.
- The mobile app on a device. It typechecks and bundles for Android and iOS.
- The full face pipeline (mode E). There was no consented multi-view face capture.

**Blocked by hardware or licences:**
- InstantMesh, MonST3R and VGGT: CUDA, and non-commercial licences.
- COLMAP PatchMatch: needs a CUDA build.
- OpenMVS: binaries not installed.
- APK/IPA builds: need EAS accounts or local SDKs.

## First things to do on a new machine
1. **Linux + NVIDIA box:**
   - Run `docker compose --profile gpu up --build`. Confirm migrations apply on Postgres, jobs go through Celery, and artifacts land in MinIO.
   - Then run `pytest -m model` inside the GPU worker.
2. **CUDA models:** with CUDA available, install the CUDA pycolmap build and OpenMVS. Run mode C with the `quality` profile and compare against the CPU dense result on SceauxCastle.
3. **Non-commercial models:** if they are acceptable for your use, run `python scripts/install_models.py vggt monst3r instantmesh`, then smoke-test the VGGT, MonST3R and InstantMesh adapters. None has been executed. Expect API drift against their pinned upstream revisions.
4. **Android preview APK:** run `eas build -p android --profile preview`. Test capture, offline drafts, resumable upload, job polling and the viewer against a LAN API.

## Research work still open
See [research-methodology.md](research-methodology.md), "Next experiments". In brief, every current result is one seed on one scene.
- The frame-count benchmark is now evaluated correctly (camera-based alignment). It needs seeds, degradations and a full orbit.
- The anomaly-fusion ablation shows no measurable effect yet. It needs a ground-truth scene and a severity sweep.
- The GRU temporal model and Mahalanobis are tied on independent per-frame corruptions. They need temporally structured corruptions or labelled real captures.
- Fiducial metric scale is verified only on synthetic geometry. Print `yor markers` and capture a caliper-measured object.
- The adaptive evidence–prior objective, covariance-intersection fusion and the fiducial loss are unit-tested library code. No default pipeline calls them yet.

## Known traps
- **Benchmark reference alignment.** Without `referenceCameras` it falls back to ICP, which gives meaningless numbers on SfM output in an arbitrary gauge. That is how the first frame-count run reported F ≈ 0.005.
- **Keyframe file names** carry the sample index, not the decoded frame index. Use the `_<ms>ms` timestamp.
- **Settings env vars** have no inner underscores (`YOR_DATABASEURL`). A misspelt variable is silently ignored and the SQLite default is used.
- **JWT secret check.** The API refuses to start on a non-SQLite database while `YOR_JWTSECRET` is the default.
- **Dataset paths.** Experiment dataset paths submitted through the API must lie under `YOR_DATASETSROOT`.
- **Polling cadence.** Uvicorn's keep-alive is 5 s, so clients polling faster than that can hit "server disconnected" races. The web and mobile clients poll every 3 s.
- **Checkpoint reuse.** Stage checkpoints make reruns fast. Delete the run directory for cold timings, or after changing pipeline code that a checkpoint would skip.

## Data and generated files
- `data/datasets/SceauxCastle` comes from the openMVG sample repo (© Pierre Moulon). It is downloaded, not committed.
- `data/synthetic/` holds the synthetic renders, made by `scripts/render_synthetic_video.py`.
- `runs/`, `data/work/` and `data/*.db` are local outputs and are ignored by git.
- The workspace was not a git repository when this was written. Run `git init` and make a first commit before wiring up CI.
