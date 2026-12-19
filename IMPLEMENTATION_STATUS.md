# Implementation status

Status values:
- **VERIFIED**: run end to end on this machine with real models and data, and the output was checked.
- **IMPLEMENTED_UNVERIFIED**: the code is complete but has not been run end to end here.
- **BLOCKED**: an external constraint prevents running it here (the constraint is named).
- **IN_PROGRESS**: partially built.
- **NOT_STARTED**: not built.

The verification machine is Windows 11 on ARM64 (Snapdragon X Elite, 12 cores, 32 GB RAM, Adreno GPU, no CUDA). It uses x64 Python 3.11 under emulation, Node 26 and ffmpeg 8.1. There is no Docker, Java/Android SDK, C++ compiler, COLMAP binary or OpenMVS. Last updated 2026-12-16.

## Reconstruction modes

| Mode | Status | Evidence / notes |
|---|---|---|
| A: one-shot object (TripoSR) | VERIFIED | `chair.png`: 17 s inference and 18 s extraction on CPU. Faces not visible in the input are labelled `GENERATIVE`, visible ones `MONOCULAR_ESTIMATED`. The MoGe height estimate (1.164 m) is marked *uncalibrated*. The fabrication run flags self-intersections honestly. `high-fidelity` end to end on three local photos (2026-12-16): 742–1,580 s, 1.1–1.8 M faces with relief detail and a 4096² photo texture; metric height from MoGe-2 was wrong by 2–4× on close-up portraits (still marked uncalibrated). |
| A: one-shot object (InstantMesh) | BLOCKED | Needs CUDA and nvdiffrast (non-commercial). The adapter is written (`adapters/instantmesh.py`) but not run. |
| B: single-image scene (MoGe-2) | VERIFIED | Synthetic frame against ray-cast ground truth (2026-12-15): AbsRel 0.046 median-scaled, 0.056 unscaled; δ<1.25 0.976. The predicted focal length was 338.7 px against a true 415.7 px, so lateral 3D positions carry that error. `scene_surface` holds visible surfaces only. |
| B: layered occlusion completion | VERIFIED (1 synthetic frame) | `scene_surface_completed` fills background hidden behind objects (grey closing; interpolation only), labelled `INTERPOLATED`. On the synthetic frame, hidden-floor AbsRel against the analytic ground plane is 0.020 median and 0.057 at the 90th percentile (19,594 pixels), against 0.028 for the visible floor. Also checked on a real handheld photo: it fills the floor hole behind the subject. Complex hidden geometry is not recoverable from one view. |
| Upright display orientation | VERIFIED | GLB exports carry a y-up node transform and the sidecar records rotation and capture viewpoint. The studio opens on the capture camera. Unit-tested: the rotation is proper and maps OpenCV down/forward to −y/−z. `tsc` and `next build` pass; not yet driven in a browser. |
| C: multi-image (COLMAP + CPU dense stereo + TSDF) | VERIFIED | SceauxCastle: 11/11 images registered, 0.66 px, dense stereo about 0.14% median relative depth error against sparse points. Also run through the API (8 keyframes, 0.28 px) and viewed in the web studio. |
| C: VGGT backend | IMPLEMENTED_UNVERIFIED | `adapters/vggt.py` follows the upstream API. Weights are CC-BY-NC and were not downloaded. Not wired into a pipeline mode. |
| C: COLMAP PatchMatch / OpenMVS dense | BLOCKED | PatchMatch needs a CUDA pycolmap build. OpenMVS binaries are absent. `adapters/classical.py` raises a clear error when they are missing. |
| D: video (native / 33.3 / 50 / 100 / 200 ms / custom / adaptive) | VERIFIED | Synthetic orbit: 180 decoded → 120 samples at 50 ms → 10 keyframes → 10/10 registered, 0.33 px, 31 s. No timestamp is emitted twice (asserted in `test_video_pipeline_reconstructs_orbit`). Against the ground-truth mesh, after aligning on ground-truth cameras: F-score 0.56 at 2 cm and 0.67 at 5 cm, precision 0.74 at 2 cm; 98% of sparse points within 2 cm. See `docs/research-methodology.md`. |
| E: face / head (MediaPipe masks, fiducial scale, bust) | IMPLEMENTED_UNVERIFIED | MediaPipe landmarks work on a single face image (`police_woman.png`). The full multi-view face pipeline has not been run: no consented multi-view face capture was available. |
| F: dynamic (MoGe-2 + optical flow + motion segmentation) | VERIFIED | Synthetic dynamic video, 30 frames, about 297 s. The motion mask covers the moving sphere, with false positives at static silhouettes (mean 4.6% of points labelled dynamic per frame, peak 11%). No ground-truth motion masks, so segmentation accuracy is not measured. Output is time-indexed: per-frame PLY and `geometry_sequence.npz`. |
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
| Photo-projected UV texture (single-view) | VERIFIED | 10-image study (2026-12-16): from the input view, PSNR 31.0 dB / SSIM 0.89 against 17.2 dB / 0.46 for TripoSR vertex colours. Baked once on the coarse mesh and transferred to the detailed mesh. GLB carries the texture plus `_color`. See `docs/research/single-view-study.md`. |
| Frequency-split relief transfer (TripoSR low-pass + MoGe-2 high-pass) | VERIFIED (synthetic ground truth) | Four rendered models with true shape: front F@1% 0.449 to 0.494, front normal consistency 0.767 to 0.783 against raw TripoSR (band 0.08, 2 subdivisions). Hard-surface objects gain more with band 0.25; rounded ones lose. |
| Adversarial detail synthesis (per-job PatchGAN fit) | VERIFIED, off by default | Hold-out on 10 images: high-frequency ratio 0.97 (photo = 1) and lowest patch SWD on 6/10, but −1.2 dB PSNR against TripoSR colours. A rendering option only; never enabled through the API; weights discarded after the job. |
| 360° shape prior (TripoSG, registered to the photo) | VERIFIED (4 ground-truth objects, 3 photos) | `high-fidelity` profile. 16-view normal ring against ground truth (2026-12-18, `runs/gt2`), side-view mean normal error TripoSR → TripoSG: head 14.9° → 13.0°, armadillo 57.1° → 23.6°, bunny 31.1° → 18.5°, Suzanne 30.9° → 9.5°; silhouette IoU from the sides 0.41–0.83 → 0.83–0.94. Back better on 3 of 4 (head worse, 12.8° → 15.5°). Pose search places each axis rotation by the photo's outline as well as by ICP. Degenerate samples (thin fragmented shells) are detected on a 32³ grid and resampled; this happened on 2 of 3 photos: one recovered with seed 1, and the other failed with seeds 0, 1 and 2, so it keeps TripoSR's shape. 1–2 h per sample on this CPU. See `docs/research/single-view-sides.md`. |
| Eyeglasses handling (face parsing + frame split) | VERIFIED (1 photo) | Local SegFormer face parsing (non-commercial weights, opt-in). The photo's frame is painted out of the projection; the prior's 3D frame, found by depth protrusion, takes the frame colour from every side. Checked visually on one consented photo: no ghost frame on the skin and a dark frame at every azimuth. The 3D frame is thicker than the real one. |
| Class-aware harmonic fill of unseen colour | VERIFIED (visual, 2 subjects) | Photo colours carried over the unseen surface by a Laplace solve, per hair / skin / clothing class; labelled interpolated. Removes TripoSR's colour blotches on the sides and back (head scan and one photo). No colour metric against ground truth for the unseen side yet. |
| Rule-based face classes and eyeglasses (no research-only model) | VERIFIED (3 photos) | MediaPipe landmarks plus the photo's skin colour; used whenever face parsing is not enabled. Agreement with the parser: 97.7 % / 89.1 % / 88.3 % of foreground pixels (even, red and purple light). Lower-rim glasses score 0.53-1.50 with frames, 0.06-0.39 without (threshold 0.45; two negatives only). [docs/research/face-texture.md](docs/research/face-texture.md) |
| Unseen texture: per-texel visibility, hair rules, random-phase detail | VERIFIED (visual, 1 subject, full high-fidelity runs 2026-12-18/19) | `runs/personal/danish1-v3`, `danish1-v4`. Beard counts as skin; clothing stops at the highest collar the photo saw, so the neck and jaw fill as skin. Seam follows a ray-cast depth test instead of triangle edges; UV slivers no longer leave dark specks; back of head is hair and the suit back stays clothing; unseen hair, skin and clothing carry random-phase noise from a uniform, colour-typical photo patch (generative, labelled). No numeric texture metric for unseen regions. |
| Hair normal map | IMPLEMENTED | Tangent-space normal map from texture luminance in the GLB material, hair only (clothing dropped: it put false relief on the suit); shading cue, not geometry. Not checked in an external renderer. |
| Eyeglasses traced from the photo, frame built as its own part | VERIFIED (1 photo, full high-fidelity run 2026-12-19) | `runs/personal/danish1-v4`. Rims traced as closed contours by dynamic programming over polar rays; TripoSG conditioned on the photo with the frame painted out; leftover thin ghost frame found by inward-ray thickness (1,105 vertices) and flattened; frame front extruded from the photo's mask on a plane in front of the face, temples as tubes to the ears. Critic against the photo's frame: outline IoU 0.285 → 0.644, area 2.1× → 0.94×. One temple too faint to trace (its tube is extrapolated). |
| Adversarial texture critic and bake search | VERIFIED (1 photo) | `yor/evaluation/critic.py`, `yor/reconstruction/adversarial.py`; on by default in high-fidelity and research. Classifier two-sample test on photo patches against renders at 9 new azimuths, plus landmarks, input colour, glasses overlap and faces found. On `danish1-v4`: score 0.592 against threshold 0.7, not passed; discriminator AUC 0.89–1.0, so unseen texture does not yet pass for the photo. The search exploited the critic's patch-scale blind spot (blotchy wide-band detail scored higher); the band is now capped at the scale the critic can judge. |
| Separable parts export (`*_parts.glb/.obj/.3mf`) | VERIFIED (unit test + 1 run) | Named objects: skin, hair, clothing, eyes, eyebrows, lips, glasses. Unit test reloads GLB and 3MF and checks names and face counts. Single-view textured meshes only; multi-image and video exports unchanged. |
| Slope-continuous hidden-depth fill with per-hole self-validation | VERIFIED (synthetic) | Augmentation benchmark on 6 ray-cast scans with pasted occluders: median AbsRel 0.0013 against 0.218 for the previous grey closing. On the synthetic scene the per-hole ring check keeps the closing, so the hidden-floor numbers are unchanged. |
| Learned hidden-depth fill (U-Net trained by occluder augmentation) | VERIFIED, no net gain | Trained on 4 scans + procedural shapes, head and helmet held out. On held-out random views: −12% median and −20% 90th-percentile error against the biharmonic fill. On full-size held-out input views it is worse alone (0.13% against 0.10%) and level inside the per-hole selection. Optional (`.models/depth-fill/model.pt`); holes it fills are labelled GENERATIVE. |
| Ring-of-views normal evaluation | VERIFIED | `scripts/side_normal_eval.py`: 16 views, scaled-ICP alignment, per-view angle / <20° / IoU. 5 unit tests. Photo mode compares the input view against MoGe-2 normals (an estimate, not truth). |

## Platform

| Area | Status | Notes |
|---|---|---|
| Core representation, provenance, `.yor` archives | VERIFIED | Unit tests cover path-traversal, symlink, zip-bomb and checksum rejection. |
| FastAPI backend (auth, projects, resumable uploads, jobs, SSE, artifacts, exports, archives, experiments) | VERIFIED (SQLite + inline worker) | 5 API integration tests, plus a live end-to-end run from the web origin with a CORS check. |
| Postgres + Alembic | VERIFIED | Neon Postgres (production): `alembic upgrade head` applied (16 tables). Live jobs read and write it, verified 2026-12-15. |
| Celery + Redis worker | IMPLEMENTED_UNVERIFIED | No Redis available here; the inline executor runs the same `executeJob`. |
| S3 / MinIO storage | VERIFIED (Neon S3-compatible store) | Live 2026-12-15: presigned multipart upload from the web origin (CORS, ETag), list_parts confirm, ranged reads, presigned GLB/STL/`.yor` downloads. MinIO not exercised. |
| Docker Compose (CPU/GPU profiles) | IMPLEMENTED_UNVERIFIED | Docker is not installed here. |
| GitHub Actions CI | IMPLEMENTED_UNVERIFIED | The workflow is written; it has not run (the workspace is not a git repository). |
| Web app (Next.js 16, R3F) | VERIFIED | `tsc` and `next build` pass. Driven in headless Edge: login, dashboard, new reconstruction, model registry, studio (GLB with vertex / confidence / provenance colouring, camera frustums, anomaly timeline with frame inspection, export with printability report). |
| Web browser-camera capture | IMPLEMENTED_UNVERIFIED | The headless browser has no camera. |
| Mobile app (Expo SDK 58, Expo Router) | IMPLEMENTED_UNVERIFIED | `tsc`, `expo-doctor` (20/20) and `expo export` for Android and iOS (Hermes bundle) pass. Not run on a device or emulator. |
| Android APK | BLOCKED | No Java/Android SDK here. Use `eas build -p android --profile preview` (needs an Expo account). |
| iOS build | BLOCKED | Needs macOS/Xcode or EAS with an Apple developer account. |
| Vercel deployment of the web app | VERIFIED | https://yor-reconstruction.vercel.app (`yor-silk.vercel.app` 308-redirects there; checked 2026-12-18), built with `NEXT_PUBLIC_API_URL=https://yor-api.vercel.app` (checked in the served bundle); CORS preflight from that origin passes. Not driven in a browser against production. |
| Production backend (Vercel Function + Sandbox worker) | VERIFIED (CPU) | https://yor-api.vercel.app. Live end-to-end on 2026-12-15, from the web origin: register, upload, plan, job in a Sandbox, artifacts, STL export (in a Sandbox), `.yor` archive, metrics, account delete. Single-view (TripoSR): completed in 82 s with 7 artifacts. Video (synthetic orbit, 6 s): completed in 41 s with 35 artifacts and 11 COLMAP-registered images (mean reprojection 0.33 px). Multi-image and face modes not run live. Hobby Sandbox CPU allowance limits volume. |

## Test run (2026-12-17)

- `pytest`: 82 passed in 252 s (model tests excluded).

## Test run (2026-12-16)

- `pytest`: 66 passed in 128 s. This covers unit tests (including relief transfer and texture baking), API integration and the video pipeline on the synthetic orbit; model tests are excluded.
- `apps/web`: `tsc --noEmit` and `next build` pass. `apps/mobile`: `tsc --noEmit` passes.

## Test run (2026-12-09)

- `pytest`: 56 passed in 82 s. This covers unit tests, API integration and the video pipeline on the synthetic orbit; model tests are excluded.
- `pytest -m model`: 5 passed in 179 s. This covers TripoSR, MoGe-2, MediaPipe, COLMAP and the dynamic pipeline.
- `apps/web`: `tsc --noEmit` passes. `apps/mobile`: `tsc --noEmit` and `expo-doctor` (20/20) pass.
