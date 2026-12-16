# Implementation status

Status values:
- **VERIFIED**: run end to end on this machine with real models and data, and the output was checked.
- **IMPLEMENTED_UNVERIFIED**: the code is complete but has not been run end to end here.
- **BLOCKED**: an external constraint prevents running it here (the constraint is named).
- **IN_PROGRESS**: partially built.
- **NOT_STARTED**: not built.

The verification machine is Windows 11 on ARM64 (Snapdragon X Elite, 12 cores, 32 GB RAM, Adreno GPU, no CUDA). It uses x64 Python 3.11 under emulation, Node 26 and ffmpeg 8.1. There is no Docker, Java/Android SDK, C++ compiler, COLMAP binary or OpenMVS. Last updated 2026-12-09.

## Reconstruction modes

| Mode | Status | Evidence / notes |
|---|---|---|
| A: one-shot object (TripoSR) | VERIFIED | `chair.png`: 17 s inference and 18 s extraction on CPU. Faces not visible in the input are labelled `GENERATIVE`, visible ones `MONOCULAR_ESTIMATED`. The MoGe height estimate (1.164 m) is marked *uncalibrated*. The fabrication run flags self-intersections honestly. |
| A: one-shot object (InstantMesh) | BLOCKED | Needs CUDA and nvdiffrast (non-commercial). The adapter is written (`adapters/instantmesh.py`) but not run. |
| B: single-image scene (MoGe-2) | VERIFIED | Scene run in 14 s. The output contains only visible surfaces and says so in its metadata. |
| C: multi-image (COLMAP + CPU dense stereo + TSDF) | VERIFIED | SceauxCastle: 11/11 images registered, 0.66 px, dense stereo about 0.14% median relative depth error against sparse points. Also run through the API (8 keyframes, 0.28 px) and viewed in the web studio. |
| C: VGGT backend | IMPLEMENTED_UNVERIFIED | `adapters/vggt.py` follows the upstream API. Weights are CC-BY-NC and were not downloaded. Not wired into a pipeline mode. |
| C: COLMAP PatchMatch / OpenMVS dense | BLOCKED | PatchMatch needs a CUDA pycolmap build. OpenMVS binaries are absent. `adapters/classical.py` raises a clear error when they are missing. |
| D: video (native / 33.3 / 50 / 100 / 200 ms / custom / adaptive) | VERIFIED | Synthetic orbit: 180 decoded → 120 samples at 50 ms → 10 keyframes → 10/10 registered, 0.33 px, 31 s. No timestamp is emitted twice (asserted in `test_video_pipeline_reconstructs_orbit`). Against the ground-truth mesh, after aligning on ground-truth cameras: F-score 0.56 at 2 cm and 0.67 at 5 cm, precision 0.74 at 2 cm; 98% of sparse points within 2 cm. See `docs/research-methodology.md`. |
| E: face / head (MediaPipe masks, fiducial scale, bust) | IMPLEMENTED_UNVERIFIED | MediaPipe landmarks work on a single face image (`police_woman.png`). The full multi-view face pipeline has not been run: no consented multi-view face capture was available. |
| F: dynamic (MoGe-2 + optical flow + motion segmentation) | VERIFIED | Synthetic dynamic video, 30 frames, about 297 s. The motion mask covers the moving sphere. Output is time-indexed: per-frame PLY and `geometry_sequence.npz`. |
| F: dynamic (MonST3R) | BLOCKED | Needs CUDA for practical runtimes; CC-BY-NC-SA. `adapters/monst3r.py` follows upstream `demo.py` but has not been run. |
| G: progressive refinement | VERIFIED (code path) | Run through `/projects/{id}/refine`: the prior is aligned with scale-aware ICP (fitness 1.0) and fused, giving version v2 with a `progressive_fused` mesh. Only re-run on the same images; improvement from *new* coverage has not been measured. |
| H: automatic recommendation + override | VERIFIED | `/plan` recommends `multi-image` for 11 images. Blocked modes are listed with reasons. The web and mobile UIs let the user override. |

## Research contributions

| Item | Status | Notes |
|---|---|---|
| AprilTag 36h11 boards (PNG/PDF/JSON, 50 mm scale bar) | VERIFIED | `yor markers`; unit-tested detection and IPPE pose (residual < 1.5 px). |
| Fiducial metric scale (DLT triangulation, edges + diagonals, MAD) | VERIFIED (synthetic) | Unit tests with known geometry. No physical printed-marker capture was made. |
| Fiducial loss L_fid in the joint objective (`fusion/objective.py`) | IMPLEMENTED_UNVERIFIED | Unit-tested optimiser; not called by the default pipelines. |
| Facial deformation decomposition | IMPLEMENTED_UNVERIFIED | `decomposeFacialMotion` / `expressionChange`; expression change is written to `face_landmarks.json` in face mode. |
| Heuristic / Mahalanobis / Isolation Forest frame anomalies | VERIFIED | Run in every multi-view job. Per-frame explanations appear in the web studio. |
| Geometry-conditioned anomaly (viewpoint-regressed features) | VERIFIED | `geometric_scores.json` in multi-view jobs. |
| Learned temporal model (GRU forecaster) | VERIFIED (synthetic) | `yor train-temporal`: trained on 2 synthetic videos and evaluated on a third with 15% injected real image corruptions. ROC-AUC 0.985 (GRU) vs 0.990 (Mahalanobis baseline). The sample is too small to claim either is better. |
| Soft / hard / regional weights | VERIFIED | Weights feed the TSDF integration. The ablation (`configs/experiments/anomaly-fusion.yaml`) runs; see `docs/research-methodology.md` for results and caveats. |
| Adaptive keyframe utility | VERIFIED | Greedy U_t selection, with a `uniform` baseline for ablations. |
| GIY proxy | VERIFIED | Every artifact and UI labels it `isProxy: true` and states that it is NOT entropy. |
| Weighted / information / covariance-intersection / correlation-aware fusion | IMPLEMENTED_UNVERIFIED | Unit-tested library functions. The default pipeline uses weighted TSDF. |
| Weighted TSDF with measured / monocular / generative channels | VERIFIED | The dense stage in modes C/D/E. |
| Adaptive evidence–prior objective | IMPLEMENTED_UNVERIFIED | `fusion/adaptive.py`, unit-tested on grids. Progressive mode uses nearest-neighbour replacement instead. |
| Missing-data recovery (measured-only vs completed) | VERIFIED | Both variants are exported. Completed surfaces are labelled `INTERPOLATED` / `REPAIR_GENERATED`. |

## Platform

| Area | Status | Notes |
|---|---|---|
| Core representation, provenance, `.yor` archives | VERIFIED | Unit tests cover path-traversal, symlink, zip-bomb and checksum rejection. |
| FastAPI backend (auth, projects, resumable uploads, jobs, SSE, artifacts, exports, archives, experiments) | VERIFIED (SQLite + inline worker) | 5 API integration tests, plus a live end-to-end run from the web origin with a CORS check. |
| Postgres + Alembic | IMPLEMENTED_UNVERIFIED | `alembic upgrade head` / `downgrade base` / `check` verified on SQLite. Postgres DDL renders offline (16 tables). No Postgres server was available. |
| Celery + Redis worker | IMPLEMENTED_UNVERIFIED | No Redis available here; the inline executor runs the same `executeJob`. |
| S3 / MinIO storage | IMPLEMENTED_UNVERIFIED | Local storage verified; the S3 code paths were not exercised. |
| Docker Compose (CPU/GPU profiles) | IMPLEMENTED_UNVERIFIED | Docker is not installed here. |
| GitHub Actions CI | IMPLEMENTED_UNVERIFIED | The workflow is written; it has not run (the workspace is not a git repository). |
| Web app (Next.js 16, R3F) | VERIFIED | `tsc` and `next build` pass. Driven in headless Edge: login, dashboard, new reconstruction, model registry, studio (GLB with vertex / confidence / provenance colouring, camera frustums, anomaly timeline with frame inspection, export with printability report). |
| Web browser-camera capture | IMPLEMENTED_UNVERIFIED | The headless browser has no camera. |
| Mobile app (Expo SDK 58, Expo Router) | IMPLEMENTED_UNVERIFIED | `tsc`, `expo-doctor` (20/20) and `expo export` for Android and iOS (Hermes bundle) pass. Not run on a device or emulator. |
| Android APK | BLOCKED | No Java/Android SDK here. Use `eas build -p android --profile preview` (needs an Expo account). |
| iOS build | BLOCKED | Needs macOS/Xcode or EAS with an Apple developer account. |
| Vercel deployment of the web app | VERIFIED (frontend only) | Live at https://yor-silk.vercel.app; build fixed on 2026-12-15 (framework preset was FastAPI and files outside `apps/web` were excluded). On 2026-12-14 the deployed bundle was found calling `http://localhost:8000`: `NEXT_PUBLIC_API_URL` was unset and no backend is deployed, so registration failed with "Failed to fetch". Production builds no longer fall back to localhost; the login page takes the API server URL, and unreachable-API errors name the cause (no URL, HTTP from HTTPS, unreachable or CORS). |
| Production backend | BLOCKED | No public API yet. `scripts/serve_public.ps1` (API + Cloudflare quick tunnel + Vercel env update and rebuild) is written; its Vercel steps were tested individually on 2026-12-15, but the tunnel was not started from the agent session, so the live site has not completed a reconstruction. CORS, register and login against the `https://yor-silk.vercel.app` origin verified locally. |

## Test run (2026-12-09)

- `pytest`: 56 passed in 82 s. This covers unit tests, API integration and the video pipeline on the synthetic orbit; model tests are excluded.
- `pytest -m model`: 5 passed in 179 s. This covers TripoSR, MoGe-2, MediaPipe, COLMAP and the dynamic pipeline.
- `apps/web`: `tsc --noEmit` passes. `apps/mobile`: `tsc --noEmit` and `expo-doctor` (20/20) pass.
