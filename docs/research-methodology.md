# Research methodology

This page covers how YOR's research claims are tested, the numbers we have so far, and what those numbers do and do not show. Every result here came from a run on the verification machine described in [IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md): Windows ARM64, CPU only, x64 Python under emulation.

## How experiments run

`yor benchmark --config <yaml>` runs every variant × seed in a config through the same `runPipeline` the API uses. It then writes `results.json`, which records the spec, environment, package versions, model revisions and one row per run, and a flat `results.csv` to `runs/experiments/<name>/`.

- **Corruptions** are applied to *copies* in `<run>/corrupted_inputs`, and the originals are never modified. Available types: `motionBlur`, `defocusBlur`, `underexposure`, `overexposure`, `compression`, `occlusion`, `dropFrames`. Each is seeded.
- **Reruns resume from stage checkpoints.** A second run of the same config reuses completed stages, so its `wallSeconds` drops to under a second. Delete `runs/experiments/<name>` for a cold timing.
- **Reference comparison** applies when the config has `reference`, a ground-truth mesh. The predicted `*_optimized.npz` mesh is aligned to it, then Chamfer L1, Hausdorff and precision / recall / F-score at each threshold are computed on 100k surface samples.
  - With `referenceCameras` (ground-truth camera JSON), alignment is a closed-form Umeyama similarity. It fits the estimated camera centres and a point along each optical axis to the ground truth. Keyframes are matched to ground-truth frames **by timestamp**, because the number in a keyframe name is the sample index, not the decoded frame index. No ICP is used, so surface error includes pose error.
  - Without `referenceCameras` it falls back to scale-aware ICP from 24 rotations. This is only reliable when the prediction and reference are already roughly in the same frame. It is **not** reliable for SfM output in an arbitrary gauge (see "Frame-count: what went wrong first" below).
- **Recall is bounded by coverage.** A capture that sees part of the object cannot recall the rest, so compare recall only between variants of the same capture.

## Experiment 1: video sampling interval (`configs/experiments/frame-count.yaml`)

**Question:** how do the sampling interval and keyframe selection affect accuracy and cost?

**Data:** the synthetic orbit video from `scripts/render_synthetic_video.py`, with a ground-truth mesh and per-frame cameras.

| Item | Value |
|---|---|
| Video | 6 s, 30 fps, 960×720 |
| Camera path | an arc in front of the scene, not a full orbit |
| Pipeline | mode `video`, profile `fast`, seed 0 |

Results, after camera-based alignment:

| Variant | Keyframes registered | Reproj. (px) | Chamfer L1 (m) | Precision @2 cm | F @2 cm | F @5 cm | F @10 cm | Camera-centre RMSE after alignment (m) | Cold wall time |
|---|---|---|---|---|---|---|---|---|---|
| 50 ms + utility selection | 10/10 | 0.326 | 0.114 | 0.744 | 0.563 | 0.671 | 0.731 | 0.0028 | 29 s |
| 100 ms + utility selection | 12/12 | 0.337 | 0.091 | 0.785 | 0.588 | 0.732 | 0.789 | 0.0017 | 27 s |
| 200 ms + utility selection | 11/11 | 0.329 | 0.103 | 0.751 | 0.541 | 0.713 | 0.769 | 0.0007 | 24 s |
| 50 ms + uniform selection (10) | 9/10 | 0.346 | 0.153 | 0.812 | 0.418 | 0.554 | 0.627 | 0.0014 | 23 s |

Viewing-direction error after alignment is 0.01–0.08° in every run. After the same alignment, 98–99% of the sparse SfM points lie within 2 cm of the ground-truth surface.

**What this supports:**

- Every interval registers all of its selected keyframes.
- At these intervals, accuracy is roughly flat. Removing redundant frames at 100–200 ms did not hurt on this clean, slow synthetic arc.
- Utility-based selection recalls more of the surface than uniform selection with the same keyframe budget (F @5 cm 0.67–0.73 vs 0.55). Uniform selection is slightly more precise, but it covers less.

**What it does not support:**

- One seed and one synthetic scene give no variance estimate.
- The orbit has no blur, noise or exposure change.
- Do not read the 100 ms "win" as a trend.
- Precision is below 1 partly because the TSDF surface extends past the ground-truth geometry (the reference is a finite ground patch plus objects).

**Frame-count: what went wrong first.** The first run used ICP alignment and reported F @2 cm ≈ 0.005 and Chamfer ≈ 0.66 m. Those numbers were an evaluation bug, not a reconstruction failure:

1. ICP from an arbitrary SfM gauge converged to wrong local minima.
2. A first camera-based attempt matched keyframes by the number in the file name, which is the sample index. That gave 8–16° view errors.

Matching by timestamp fixed it, and `tests/unit/test_camera_alignment.py` now covers that case. The earlier "2.4 cm mean error" quoted for mode D came from a separate ad-hoc evaluation and is superseded by the table above.

## Experiment 2: anomaly-weighted fusion (`configs/experiments/anomaly-fusion.yaml`)

**Question:** when some inputs are degraded, does soft or hard anomaly weighting help compared with no anomaly handling?

**Data:** the SceauxCastle images (11; keyframe selection keeps 8). For the `blur-*` variants, 30% of the images (3) were given seeded `motionBlur` at severity 0.8.

| Variant | Registered | Reproj. (px) | Sparse points | Mean track length | GIY proxy | Wall time |
|---|---|---|---|---|---|---|
| clean, soft | 8/8 | 0.279 | 3223 | 4.29 | 0.476 | 24 s |
| blur, soft | 8/8 | 0.273 | 3443 | 4.03 | 0.440 | 26 s |
| blur, hard | 8/8 | 0.274 | 3440 | 4.04 | 0.440 | 25 s |
| blur, anomaly off | 8/8 | 0.290 | 3127 | 4.09 | 0.445 | 25 s |

**What this supports:** the ablation machinery works end to end. Corrupted copies are made, the variants run, and per-run metrics are recorded.

**What it does not support:** any claim that anomaly weighting improves the reconstruction.

- The differences are within what you would expect from run-to-run variation.
- SceauxCastle has no ground-truth surface, so only proxy metrics are available.
- COLMAP registered every blurred image anyway. At this severity, blur did not break SfM, so there was little for the weighting to fix.

A real test needs a dataset with ground truth (or the synthetic orbit with corruptions), several seeds, and a severity sweep.

## Experiment 3: learned temporal anomaly model (`yor train-temporal`)

**Question:** does a GRU forecaster of per-frame quality features detect corrupted frames better than a Mahalanobis baseline?

**Setup:**

| Item | Value |
|---|---|
| Training data | 2 synthetic videos (orbit and dynamic), 120 frames |
| Evaluation data | an independent orbit render (seed 1), 50 frames |
| Injected corruptions | 15% of evaluation frames, using the real corruption functions (8 frames across all six types) |
| Frames excluded | those before the GRU window, for both detectors |

| Detector | ROC-AUC |
|---|---|
| GRU forecaster | 0.985 |
| Mahalanobis | 0.990 |

**Reading:**

- Both detectors find these injected corruptions easily.
- With 8 positives, the gap between them is noise.
- The GRU's possible advantage, catching *temporal* inconsistency that a per-frame distance misses, is not exercised by independent per-frame corruptions.

A fair comparison needs real captures with labelled bad frames, or corruptions with temporal structure such as gradual exposure drift or a moving occluder.

## The GIY proxy

`giyProxy` is a bounded composite of coverage gain, view diversity, track quality and residual confidence. **It is not an entropy or information-gain measure**, and every artifact carries `isProxy: true`. Use it to rank captures within one scene, not as an absolute quantity or across scenes. Its correlation with ground-truth accuracy has not been measured. The frame-count data has only four points, which is too few.

## Reproducing

```bash
python scripts/download_test_data.py                 # SceauxCastle (© 2012 Pierre Moulon, openMVG sample; not redistributed) + synthetic orbit/dynamic renders
python scripts/render_synthetic_video.py --seed 1 --output data/synthetic/seed1   # independent evaluation orbit
yor benchmark --config configs/experiments/frame-count.yaml
yor benchmark --config configs/experiments/anomaly-fusion.yaml
yor train-temporal --train data/synthetic/orbit/orbit.mp4 --train data/synthetic/dynamic/dynamic.mp4 \
  --eval data/synthetic/seed1/orbit/orbit.mp4 --output runs/temporal/gru.pt --corrupt-fraction 0.15
```

## Next experiments that would make claims defensible

1. **Frame count:** 5+ seeds, with blur/noise added to the synthetic orbit, a full 360° orbit, and adaptive sampling as a variant.
2. **Anomaly fusion:** rerun on the synthetic orbit with ground truth, sweeping severity (0.2–1.0) and fraction (10–50%).
3. **Temporal model:** temporally structured corruptions, and real handheld captures with hand-labelled bad frames.
4. **GIY proxy:** rank correlation against F-score across many captures of the same scene.
5. **Fiducial scale:** a printed board captured on a phone, compared with a caliper-measured object (not yet done; no physical capture was available).
