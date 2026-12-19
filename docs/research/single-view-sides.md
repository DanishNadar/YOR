# Single-view: the sides, the back and eyeglasses

A single photo shows one side of a subject. Everything the camera did not see has to come from a prior. This note records what was tried in December 2026 to make the unseen sides of single-view reconstructions hold up. It covers how the sides are now tested against ground truth, and what is still wrong. Numbers come from runs on this machine (Snapdragon X Elite, CPU only); the run directories are listed with each table.

## What the literature does

- **Multi-view normal diffusion, then fitting.** PSHuman (CVPR 2025) generates colour and normal maps for six views from one image with a diffusion model conditioned on SMPL-X, then deforms and remeshes a body mesh to match them. SyncHuman (2025) generates front, back, left and right colour and normal maps and syncs them with a 3D generator. In SyncHuman's X-Humans table these methods lead on Chamfer distance and normal consistency over SiTH and ECON. ECON integrates front and back normal maps with depth discontinuities (d-BiNI) and completes the rest from a body model.
- **Normal integration across discontinuities.** Bilateral Normal Integration (BiNI, Cao et al., ECCV 2022) lets depth jump where normals say an occluding edge is, without hand-set thresholds, by weighting each neighbour by how well a one-sided surface explains it. A 2025 follow-up extends it to generic central cameras (Milano et al., ICCV 2025; GPL-3.0 code). This answers the "when has a new region been crossed" question for depth edges such as glasses rims.
- **Eyeglasses specifically.** Eyeglasses 3D Shape Reconstruction from a Single Face Image (ECCV 2020) detects glasses landmarks and segments them to fit a frame model. Mesh-deformation reconstruction of thin frames (2024) deforms a frame template with differentiable rendering against the frame's silhouette. Glasses-removal face reconstruction (2024) segments the glasses with face parsing and reconstructs the face without them.

What fits here: the human-specific diffusion pipelines need SMPL-X (a registration-gated, non-commercial body model) and a GPU for practical run times. On this CPU, TripoSG's 50 flow steps already take one to two hours. A general 3D generator, with careful registration and a texture that respects what each region is, was the reachable option. Face parsing, as in the glasses-removal work, gives the glasses and the hair/skin/clothing regions locally.

## Method now in the high-fidelity profile

1. **Shape: TripoSG** (MIT) generates a closed 360-degree shape. Each sample is first checked on a $32^3$ grid: a healthy object is one solid piece, while a failed sample is a thin shell in many fragments. A failed sample is kept beside the job and sampling restarts from the next seed (up to two retries).

Registration into the TripoSR camera frame then has three steps:

1. **Pose search.** Each of the 24 axis rotations is tried three ways: pulled onto TripoSR by scaled ICP; placed by the photo's outline (TripoSR's extent in the image plane, which is reliable when its depth is not); and placed, then ICP. Poses that cover at least 0.6 of the best silhouette IoU are plausible, and among them the one closest to TripoSR's surface wins.
2. **Silhouette fit.**
3. **Head re-pose** from MediaPipe landmarks on the photo and on a clay render of the prior.

A prior that still covers less than 0.8 IoU of the photo's outline is rejected; the job keeps TripoSR's shape and says why.
2. **Face parsing** (SegFormer-B5 on CelebAMask-HQ, local, no identity, non-commercial weights) runs on a crop around the landmarks. It gives an eyeglasses class and hair, skin and clothing classes.
3. **Eyeglasses.**
   - *The photo's frame:* the dark thin part of the eyeglasses class. This is a morphological black-hat inside the class, plus the dark outer ring that catches rims touching the eyebrows. The frame is painted out of the photo (inpainting), and its median colour is kept.
   - *The prior's frame:* vertices standing proud of what lies behind them. This is a grey closing of the ray-distance map, after misses take their nearest hit's distance so silhouettes are not proud. The front view is seeded at the photo's rims and the threshold is set by Otsu. Orbit views out to 90 degrees then add the temples at a quarter of that threshold. Only pieces joined to the front frame are kept.
   - *Texture:* frame vertices take the frame colour from every side. Everything else sees the photo with the frame painted out. The ghost frame on the skin and the skin-coloured 3D frame of the first TripoSG version are both gone.
4. **Unseen colour.**
   - The photo's colours, where it saw the surface squarely (facing above 0.5), are carried over the unseen surface by harmonic interpolation, a Laplace solve on the mesh.
   - With face parsing, each unseen vertex first gets a class. It takes the class whose photo colour is nearest its tone-matched TripoSR colour. No clothing is allowed above the highest clothing the photo saw. The class map is then smoothed over the surface.
   - The class fields blend by those smoothed votes.
   - TripoSR's colour field still decides *what* is where (it knows the back of a head is hair). Its blotches no longer reach the texture.
   - These texels are labelled interpolated, not observed.
5. **Photo projection** falls off between facing 0.2 and 0.55, not 0.1 and 0.45. Grazing projections stretched a few photo pixels across the side of the head.

## How the sides are tested

`scripts/side_normal_eval.py`:

- **`gt` mode.** It renders smooth normals of the job's meshes and of the ground-truth mesh from 16 views: 8 azimuths at 10 and 40 degrees of elevation. Each mesh is first aligned with scaled ICP. It reports the per-view mean angle, the fraction under 20 degrees and the silhouette IoU, grouped into front (0 and ±45 degrees), sides (±90 and ±135 degrees) and back (180 degrees). It also writes a sheet of the normal maps.
- **`photo` mode.** For photos without ground truth, it compares the input view with MoGe-2 ViT-L normals predicted from the photo. That is a model estimate, not truth, and it says nothing about the sides.

Ground truth: the Stanford Armadillo and Bunny and Suzanne, rendered with Open3D (`scripts/render_single_view_benchmark.py`). It also uses a human head, "Infinite, 3D Head Scan" by Lee Perry-Smith (CC-BY 3.0), ray-cast with its colour map.

## Results

### Four ground-truth objects, `runs/gt2` (registration with silhouette-aware pose search)

Mean normal angle (lower is better) and silhouette IoU, averaged over the views in each group, at 10° and 40° elevation.

| Object | Mesh | Front | Sides | Back |
|---|---|---|---|---|
| Head scan | TripoSR | 16.5° / 0.88 | 14.9° / 0.83 | 12.8° / 0.79 |
| | TripoSG, registered | 15.8° / 0.93 | 13.0° / 0.89 | 15.5° / 0.88 |
| Armadillo | TripoSR | 43.6° / 0.60 | 57.1° / 0.41 | 34.6° / 0.68 |
| | TripoSG, registered | 29.3° / 0.85 | 23.6° / 0.83 | 16.8° / 0.88 |
| Bunny | TripoSR | 26.3° / 0.85 | 31.1° / 0.66 | 30.4° / 0.78 |
| | TripoSG, registered | 22.1° / 0.91 | 18.5° / 0.89 | 18.5° / 0.93 |
| Suzanne | TripoSR | 31.8° / 0.66 | 30.9° / 0.73 | 22.6° / 0.62 |
| | TripoSG, registered | 15.8° / 0.93 | 9.5° / 0.94 | 6.0° / 0.90 |

- **Sides improve on all four objects:** by 2° on the head and by 12–33° on the others.
- **TripoSR's armadillo** is a flat relief, 57° off from the side.
- **The final mesh equals the registered prior** within 0.1°. The relief stage leaves the prior's geometry alone, and only texture is added.
- **The head's back is the one regression.** The prior adds neck and trapezius relief and small bumps that the bust scan does not have. Taubin smoothing of the unseen region (20 and 60 iterations) changed it by less than 0.05°: the difference is shape, not noise.

**The registration fix that made the armadillo work.** In the first armadillo run, ICP onto TripoSR's flat relief laid the prior on its side, and the 0.9 gate rejected it (IoU 0.47). Placing each axis rotation by the photo's outline found the right pose (IoU 0.79 before refinement, 0.87 after). The gate is now 0.8.

Normal sheets: `docs/figures/normals/<object>-normals.jpg`.

### Photos whose prior fails

For two of three consented portraits, TripoSG returned a thin, fragmented shell instead of a solid head:
- 1.5–2.2% of the grid solid, against 13% for the portrait that worked;
- 38–280 separate pieces.

The night portrait failed with seeds 0, 1 and 2, so the failure follows the input, not the seed. Both photos crop to a tall, narrow bust under coloured or low light. The red portrait's sample with seed 1 was healthy (`portrait-red-v3`, silhouette IoU 0.95 after registration). The pipeline now detects this on a $32^3$ grid before decoding, resamples up to twice, and keeps TripoSR's shape when every sample fails. (`portrait-night-v3` was run before that last rule and registered a degenerate sample anyway; `portrait-night-v4` supersedes it.)

## Hidden surface behind an occluder: slope-continuous fill

Proposal: across a hole, join the two far-side points whose slopes match. Choosing the far side follows layered-depth inpainting (Shih et al., 3D Photography using Context-aware Layered Depth Inpainting, CVPR 2020). The surface behind an edge belongs to the background, so the fill extends the farther side. Matching first derivatives is a C1 join.

Two forms were tested:

- **Per scanline:** a cubic Hermite between the seen points either side of the hole along each row and column, with one-sided slopes. This is the literal pairwise version.
- **Whole hole at once:** biharmonic interpolation of log depth. It minimises curvature over the hole, so it matches value and slope all round the boundary.

In both, a one-pixel ring of mixed edge pixels is dropped, and every near pixel is excluded from the anchors.

**Augmentation benchmark** (`scripts/occlusion_fill_eval.py`). Ground-truth depth of six models was ray-cast from their input cameras (head, armadillo, bunny, Suzanne, avocado, helmet). Random near occluders were pasted over each: discs, thin bars like glasses rims, and ellipses. There were 4 seeds per model and 6 occluders per seed. Each fill was scored on the hidden pixels that had seen surface on both sides.

| Fill | AbsRel median | AbsRel 90th pct. | Normal error median |
|---|---|---|---|
| Grey closing (previous) | 0.218 | 0.296 | 27.9° |
| Scanline Hermite (pairwise snap) | 0.0023 | 0.0188 | n/a |
| Biharmonic | 0.0014 | 0.0109 | 8.8° |
| Per-hole selection (shipped) | 0.0013 | 0.0110 | 8.7° |

On the real synthetic scene (MoGe-2 depth, hidden floor), the closing remains better. The biharmonic fill there scores 0.033–0.054 median against 0.020, because MoGe's floor near contact shadows is noisy and the closing's envelope is exactly planar. The layered completion therefore validates each hole on itself. It hides a ring of seen background around the hole, predicts it with both fills, and keeps the better one; the choice is recorded in the mesh metadata (`hiddenFill`). On the scene it picks the closing for both holes, so the hidden-floor numbers in the README are unchanged. On the curved objects it picks the slope fill. The scanline version works, but it leaves 5% of pixels unfilled (no clean slope on one side) and is about 1.7× worse than the global solve.

### A learned fill trained by augmentation

**Training.** `scripts/train_depth_fill.py` trains a small U-Net (16 base channels, 4 inputs) to predict a log-depth correction on top of the biharmonic fill.
- **Data.** Ray-cast depth of the armadillo, bunny, Suzanne and avocado from random viewpoints, plus random unions of primitives. Random near occluders are pasted over each view; the depth seen around them gets a smooth bend and pixel noise, like an estimate.
- **Held out.** The head and the helmet are not used in training.
- **Size and time.** 6,000 crops of 96 px, 10 epochs on this CPU, about 9 hours.
- **Checkpoint.** The last epoch is kept; choosing the best epoch on the held-out scans would leak them.

**Results on held-out random views** (same crop size and render scale as training):

| | Median error | 90th percentile |
|---|---|---|
| Biharmonic fill | 0.54% | 3.56% |
| Learned fill | 0.47% | 2.84% |

**Results in the benchmark above** (held-out head and helmet, full-size input views):

| Fill | Median error | 90th percentile |
|---|---|---|
| Biharmonic | 0.10% | 0.51% |
| Learned | 0.13% | 0.58% |
| Per-hole selection with the learned fill | 0.09% | 0.48% |
| Per-hole selection without it | 0.09% | 0.49% |

The learned fill does not transfer from the training crop scale to the larger input views. With the per-hole ring check it costs nothing, because the check only keeps it where it predicts the hidden ring better. Holes it wins are labelled `GENERATIVE`, not `INTERPOLATED`, because they are a model's prediction.

The pipeline uses it only when `.models/depth-fill/model.pt` exists. Next steps that would likely help:
- training at the scale it is used at;
- far more scans than four.
