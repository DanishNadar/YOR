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
| 50 ms + utility selection | 10/10 | 0.326 | 0.113 | 0.746 | 0.565 | 0.674 | 0.732 | 0.0027 | 29 s |
| 100 ms + utility selection | 12/12 | 0.337 | 0.090 | 0.782 | 0.589 | 0.733 | 0.788 | 0.0017 | 27 s |
| 200 ms + utility selection | 11/11 | 0.329 | 0.105 | 0.753 | 0.539 | 0.715 | 0.771 | 0.0007 | 26 s |
| 50 ms + uniform selection (10) | 9/10 | 0.344 | 0.142 | 0.808 | 0.432 | 0.579 | 0.650 | 0.0013 | 27 s |

Viewing-direction error after alignment is 0.01–0.08° in every run. After the same alignment, 98–99% of the sparse SfM points lie within 2 cm of the ground-truth surface.

**What this supports:**

- Every interval registers all of its selected keyframes.
- At these intervals, accuracy is roughly flat. Removing redundant frames at 100–200 ms did not hurt on this clean, slow synthetic arc.
- Utility-based selection recalls more of the surface than uniform selection with the same keyframe budget (F @5 cm 0.67–0.73 vs 0.58). Uniform selection is slightly more precise, but it covers less.

**What it does not support:**

- One seed and one synthetic scene give no variance estimate.
- The orbit has no blur, noise or exposure change.
- Do not read the 100 ms "win" as a trend.
- Precision is below 1 partly because the TSDF surface extends past the ground-truth geometry (the reference is a finite ground patch plus objects).

**Frame-count: what went wrong first.** The first run used ICP alignment and reported $F_{2\,	ext{cm}} pprox 0.005$ and Chamfer $pprox 0.66$ m. Those numbers were an evaluation bug, not a reconstruction failure:

1. ICP from an arbitrary SfM gauge converged to wrong local minima.
2. A first camera-based attempt matched keyframes by the number in the file name, which is the sample index. That gave 8–16° view errors.

Matching by timestamp fixed it, and `tests/unit/test_camera_alignment.py` now covers that case. The earlier "2.4 cm mean error" quoted for mode D came from a separate ad-hoc evaluation and is superseded by the table above.

## Experiment 2: anomaly-weighted fusion (`configs/experiments/anomaly-fusion.yaml`)

**Question:** when some inputs are degraded, does soft or hard anomaly weighting help compared with no anomaly handling?

**Data:** the SceauxCastle images (11; keyframe selection keeps 8). For the `blur-*` variants, 30% of the images (3) were given seeded `motionBlur` at severity 0.8.

| Variant (3 seeds) | Registered | Reproj. (px) | GIY proxy | F@1 % against the clean run | Wall s |
|---|---|---|---|---|---|
| clean, soft | 8/8 | 0.277 ± 0.005 | 0.432 ± 0.007 | – | 30.8 ± 1.4 |
| blur, soft | 8/8 | 0.290 ± 0.022 | 0.423 ± 0.006 | 0.970 ± 0.016 | 24.8 ± 2.6 |
| blur, hard | 8/8 | 0.288 ± 0.019 | 0.428 ± 0.011 | 0.969 ± 0.015 | 26.0 ± 3.3 |
| blur, anomaly off | 8/8 | 0.298 ± 0.013 | 0.416 ± 0.012 | 0.962 ± 0.019 | 28.1 ± 3.6 |

Blurred runs are scored against the clean run with the same seed, aligned by Umeyama on their shared cameras. ICP alignment was tried first and converged to wrong optima on about a third of runs, which produced bimodal scores.

**What this supports:** the ablation machinery works end to end. Corrupted copies are made, the variants run, and per-run metrics are recorded.

**What it does not support:** any claim that anomaly weighting improves the reconstruction.

- The differences are within what you would expect from run-to-run variation.
- SceauxCastle has no ground-truth surface, so only proxy metrics are available.
- COLMAP registered every blurred image anyway. At this severity, blur did not break SfM, so there was little for the weighting to fix.

The ground-truth version follows as Experiment 4.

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

## Experiment 4: anomaly weighting with ground truth (`configs/experiments/anomaly-synthetic.yaml`)

**Data:** 15 frames of the synthetic orbit, 400 ms apart, with the true surface and cameras. 30 % of frames were given seeded `motionBlur` at severity 0.8. 3 seeds.

| Variant | Wall s | Registered | Chamfer L1 | F @2 cm | F @5 cm | Camera RMSE |
|---|---|---|---|---|---|---|
| clean, soft | 26.8 ± 2.3 | 8.0 | 0.127 ± 0.008 | 0.482 ± 0.005 | 0.615 ± 0.020 | 0.0022 ± 0.0005 |
| blur, soft | 30.3 ± 6.6 | 8.0 | 0.125 ± 0.011 | 0.509 ± 0.012 | 0.633 ± 0.007 | 0.0025 ± 0.0003 |
| blur, hard | 62.0 ± 18.4 | 8.0 | 0.126 ± 0.001 | 0.511 ± 0.025 | 0.636 ± 0.018 | 0.0025 ± 0.0003 |
| blur, anomaly off | 33.4 ± 11.5 | 8.3 | 0.138 ± 0.015 | 0.491 ± 0.044 | 0.598 ± 0.043 | 0.0037 ± 0.0009 |

**Reading:**

- Weighting the blurred frames, soft or hard, gives a slightly better surface and cameras than ignoring the blur.
- The anomaly-off variant is also the most variable across seeds.
- With three seeds the intervals overlap, so this is a direction, not a significant result.
- The blurred variants scoring slightly above the clean run is within noise. It is not evidence that blur helps.

The first version of this experiment reported $F pprox 0$. That was an evaluation bug: multi-image inputs are renamed `img_NNNNNN`, so the timestamp match against the ground-truth cameras failed. `observations/extracted/names.json` now records the original names.

## Experiment 5: runtime profiles (`configs/experiments/profiles.yaml`)

Synthetic orbit video with ground truth, seed 0, cold.

| Profile | Wall s | Peak RSS GB | Faces | Chamfer L1 | F @2 cm | F @5 cm |
|---|---|---|---|---|---|---|
| fast | 105 | 2.30 | 59,704 | 0.104 | 0.548 | 0.716 |
| balanced | 333 | 2.64 | 169,208 | 0.087 | 0.652 | 0.757 |
| high-fidelity | 1,040 | 2.72 | 388,075 | 0.080 | 0.663 | 0.771 |

Each step costs about 3× the time. The step from fast to balanced buys most of the gain: +0.10 F @2 cm.

## Experiment 6: single-image reconstruction

The study of relief transfer, photo-projected texture and adversarial synthesis has its own write-up in [research/single-view-study.md](research/single-view-study.md), with recommended settings in [research/single-view-best-practices.md](research/single-view-best-practices.md). The profile ablation (`configs/experiments/single-view.yaml`, chair and teapot) is in [research/ablation-tables.md](research/ablation-tables.md). Texture PSNR is 31–34 dB at every profile, against 18–19 dB for vertex colours. Wall times on this machine varied by up to 2× between runs of the same input.

## The GIY proxy

`giyProxy` is a bounded composite of coverage gain, view diversity, track quality and residual confidence. **It is not an entropy or information-gain measure**, and every artifact carries `isProxy: true`. Use it to rank captures within one scene, not as an absolute quantity or across scenes. Its correlation with ground-truth accuracy has not been measured. The frame-count data has only four points, which is too few.

## Reproducing

```bash
python scripts/download_test_data.py                 # SceauxCastle (© 2012 Pierre Moulon, openMVG sample; not redistributed) + synthetic orbit/dynamic renders
python scripts/render_synthetic_video.py --seed 1 --output data/synthetic/seed1   # independent evaluation orbit
yor benchmark --config configs/experiments/frame-count.yaml
yor benchmark --config configs/experiments/anomaly-fusion.yaml
yor benchmark --config configs/experiments/anomaly-synthetic.yaml
yor benchmark --config configs/experiments/profiles.yaml
yor benchmark --config configs/experiments/single-view.yaml
python scripts/analyze_experiments.py               # tables, CSVs and figures in docs/research/
yor train-temporal --train data/synthetic/orbit/orbit.mp4 --train data/synthetic/dynamic/dynamic.mp4 \
  --eval data/synthetic/seed1/orbit/orbit.mp4 --output runs/temporal/gru.pt --corrupt-fraction 0.15
```

## Next experiments that would make claims defensible

1. **Frame count:** 5+ seeds, with blur/noise added to the synthetic orbit, a full 360° orbit, and adaptive sampling as a variant.
2. **Anomaly fusion:** sweep severity (0.2–1.0) and fraction (10–50%) on the synthetic orbit, with more seeds than the three in Experiment 4.
3. **Temporal model:** temporally structured corruptions, and real handheld captures with hand-labelled bad frames.
4. **GIY proxy:** rank correlation against F-score across many captures of the same scene.
5. **Fiducial scale:** a printed board captured on a phone, compared with a caliper-measured object (not yet done; no physical capture was available).
