# Single-image object reconstruction in YOR: an ablation study of relief transfer, photo-projected texture and adversarial detail synthesis

*YOR technical report. All numbers come from real runs on one CPU workstation (12 cores, no GPU). The study harness is `scripts/single_view_study.py`, the iteration harness is `scripts/single_view_iterate.py`, and figures and tables come from `scripts/single_view_report.py`. Raw results are in `runs/study/single-view/<image>/results.json` and `runs/study/single-view/iterations.json`. The generated tables are in [single-view-tables.md](single-view-tables.md). For practical settings, see [single-view-best-practices.md](single-view-best-practices.md).*

## Abstract

One photograph does not determine a 3D shape. YOR's single-view mode starts from TripoSR, a feed-forward image-to-3D model, and adds three custom post-processing stages:

1. **Photo-projected UV texture.** It replaces TripoSR's blurry per-vertex colours on the surface the camera saw.
2. **Frequency-split relief transfer.** It keeps TripoSR's overall shape and takes fine surface relief from MoGe-2, a monocular depth model run on the original photo.
3. **Adversarial detail synthesis (optional).** A small generator, trained per job, adds photo-like texture statistics to the surface the camera did not see.

We measured every stage on ten images:

- four renders of standard 3D models, for which the true 3D shape is known;
- three of TripoSR's public example images;
- three personal photographs: a cat and two portraits.

Images were tested on up to 17 geometry configurations (10 of them sensitivity runs on the ground-truth objects) and 5 texture configurations, at two marching-cubes resolutions, plus a hold-out test of the synthesis stage. Measured against the true shapes:

- **Geometry:** the final relief stage raises the F-score at 1 % of the object diagonal on the camera-facing surface from 0.449 to 0.494, a 10 % relative gain. Normal consistency on that surface rises from 0.767 to 0.783.
- **Texture:** the photo-projected texture raises agreement with the input view from 17.2 dB to 31.0 dB PSNR, and SSIM from 0.46 to 0.89.
- **Adversarial synthesis:** it reproduces the photo's high-frequency energy almost exactly (ratio 0.97, where 1 means equal). It has the lowest patch-statistics distance to the photo on 6 of 10 images. But it lowers PSNR on held-out surface for 9 of 10 images. It is therefore a rendering option, never a default for faithful reconstruction.

The study found and fixed four defects in the first relief implementation. It also showed that TripoSR's coarse shape, not mesh resolution or texture size, limits overall accuracy.

## 1. Problem and constraints

The user requirement was a textured, geometrically clean mesh from a single photo, suitable for rendering, rigging and printing. Three project rules shape the design:

- **No simulated output.** Every metric below is measured, and every figure is a render of a real output.
- **Provenance per vertex.** Geometry the photo did not see stays labelled `GENERATIVE`. A subdivided vertex takes the weaker label of its two parents. Displaced vertices keep their labels, and relief only moves vertices the camera saw.
- **Face privacy.**
  - The portraits are processed only on the local machine.
  - Their renders are kept in the gitignored `docs/research/private/` and are not reproduced here.
  - Synthesis trains only on the job's own image, and its weights are discarded when the job ends.
  - Synthesis is off by default and cannot be switched on through the API.

## 2. Method

### 2.1 Base shape: TripoSR

TripoSR predicts a triplane NeRF from a $512 	imes 512$ crop of the foreground. Marching cubes on its density field gives a mesh with per-vertex colours. YOR records:

- the conditioning camera: position $(1.9, 0, 0)$ looking at the origin, $+z$ up, vertical field of view 40°;
- the exact crop frame (`preparedFrame`).

From these, every image pixel can be related to the mesh. The camera model was verified against the cat job: projected vertex colours correlate with the photo at r = 0.87.

### 2.2 Photo-projected texture (`yor/reconstruction/texture.py`)

1. **Atlas.** xatlas unwraps the coarse mesh. `max_iterations=0` and `max_cost=8` keep the time bounded on about 100k noisy faces.
2. **Rasterise.** Each texel stores its face id and barycentric coordinates, so it has a 3D point.
3. **Project.** Each texel point is cast into the photo. Its weight is

   $$
   w = s(\mathbf{n}\cdot\mathbf{v};\ 0.15, 0.45)\cdot \mathrm{vis}\cdot 	ilde{M},
   $$

   where $s$ is smoothstep, $\mathbf{n}$ the surface normal, $\mathbf{v}$ the direction to the camera, $\mathrm{vis} \in \{0, 1\}$ an exact ray-cast visibility test against the mesh, and $	ilde{M}$ the eroded, blurred foreground mask that keeps background pixels off the silhouette.
4. **Blend.**

   $$
   c = w\, I + (1 - w)\,igl(\mathbf{g} \odot c_{	ext{TripoSR}} + \mathbf{o}igr).
   $$

   The gain $\mathbf{g}$ and offset $\mathbf{o}$ are a per-channel linear fit, made on the seen texels, that maps TripoSR's colours onto the photo's. This keeps the unseen side consistent in tone with the seen side.
5. **Gutter dilation**, so mip-mapping does not bleed background colour into the texture.
6. **Transfer.** The texture is baked once, on the coarse mesh. The subdivided and relief-displaced mesh inherits it by closest-point lookup. Because relief moves vertices only along camera rays, each vertex's undisplaced position (stored as `reliefRatio`) lands back on the coarse surface, and the photo alignment survives.

### 2.3 Frequency-split relief transfer (`yor/reconstruction/relief.py`)

TripoSR gets the global shape roughly right but loses fine relief and leaves marching-cubes terraces. MoGe-2 recovers fine relief from the photo but is only defined up to an affine ambiguity and sees one side only. The relief stage combines the two in the camera's ray-distance domain:

1. Ray-cast the coarse TripoSR mesh from the input camera to get the model distance $D_m$ on a grid of $n^2$ pixels, $n$ = `reliefResolution`.
2. Run MoGe-2 on the original photo. Resample its point-map distance $D_p$ into the same grid using the crop frame.
3. Fit $D_m pprox a D_p + b$ on the overlap, using iterative median-absolute-deviation rejection over 4 rounds.
4. Split by frequency with a Gaussian $G_\sigma$, $\sigma = 	ext{band} 	imes n$:

   $$
   D_{	ext{target}} = G_\sigma st D_m + \Bigl[(\hat{a} D_p + \hat{b}) - G_\sigma st (\hat{a} D_p + \hat{b})\Bigr].
   $$

   The first term keeps TripoSR's low frequencies; the bracket adds MoGe-2's high frequencies.

5. Soft-limit the photo detail $h$ at $6	imes$ its robust spread $\hat{\sigma}_h$, as $6\hat{\sigma}_h 	anhigl(h / 6\hat{\sigma}_higr)$. Fade the blending weight smoothly around depth jumps (hair against background, occluding edges) and near the silhouette.
6. Subdivide the mesh by midpoint ($1 	o 4$ faces) 0–2 times. Then move each visible, camera-facing vertex along its camera ray to the target distance. "Visible" means its distance is within $0.4\,\%$ of $D_m$.
7. **Unseen smoothing.** Apply extra Taubin smoothing only to `GENERATIVE` vertices, with a weight feathered over 8 rings. This removes the terraces on the back without touching relief taken from the photo.

### 2.4 Adversarial detail synthesis (`yor/reconstruction/synthesis.py`)

This is a test-time, per-job fit:

- **Training pairs.** Crops of (TripoSR colours rendered from the input camera → photo) are taken from the seen region.
- **Generator.** A residual CNN with 4 blocks and width 32, plus a noise channel.
- **Discriminator.** A spectral-norm PatchGAN with hinge loss.
- **Loss.** $\mathcal{L} = 10\,\mathcal{L}_1 + \mathcal{L}_{	ext{adv}}$; Adam at $2 	imes 10^{-4}$ with $eta = (0.5, 0.999)$; 600 iterations.

The generator is then applied to renders from virtual cameras at azimuths 90°, 180° and 270°. Those images are projected into the texture as extra views, weighted by facing, depth visibility and mask. An L1-only generator (no adversarial term) is run as the control.

### 2.5 Evaluation protocol

**Ground-truth geometry.** Four standard models (Stanford armadillo and bunny, Khronos's DamagedHelmet, Blender's Suzanne monkey) were rendered with a known camera (`scripts/render_single_view_benchmark.py`). Scoring proceeds as follows:

1. Align the prediction to the true shape by similarity ICP, started from 15 yaw and pitch seeds; keep the best fit, then refine it.
2. Compute F-score at 1 %, 2 % and 5 % of the diagonal, on the full surface and on the **front**, meaning the true surface the input camera saw.
3. Compute Chamfer-L1 as a percentage of the diagonal.
4. Compute normal consistency, $\lvert \mathbf{n}_{	ext{pred}} \cdot \mathbf{n}_{	ext{gt}} vert$, and mean normal error on the front.

**Photometric.** The textured mesh is ray-cast from the input camera and compared with the prepared input inside the eroded foreground: PSNR and SSIM at 512 px. Silhouette IoU is reported for images without a true shape.

**Synthesis hold-out.** The seen surface is split by image column:

- train on the left 65 %;
- leave an 8 px guard band;
- score the right 35 %.

Metrics are PSNR, SSIM, the high-frequency energy ratio (Laplacian energy against the photo's; 1 is ideal) and a sliced-Wasserstein distance between $7 	imes 7$ patch distributions (lower means more photo-like statistics).

**Timing.** Every number is a cold wall-clock time, and peak resident memory is sampled. TripoSR and MoGe-2 outputs are cached per image, so post-processing variants are timed on their own.

## 3. Data

| Image | Source | True shape | Notes |
|---|---|---|---|
| armadillo, bunny | Stanford 3D scanning repository (via Open3D datasets) | yes | organic, fine relief |
| helmet | Khronos glTF sample "DamagedHelmet", CC-BY 4.0 (via Open3D) | yes | hard surface, panels |
| monkey | Blender Suzanne (via Open3D) | yes | low-poly, faceted |
| chair, robot, hamburger | TripoSR example images | no | product-style photos |
| cat | personal photo, 3000 × 4000 | no | fur, whiskers |
| portrait-red | personal photo, 554 × 1233 | no | saturated red light, low resolution |
| portrait-night | personal selfie, 3000 × 4000 | no | night, mixed light, glasses |

## 4. Results of the full study (code version v1)

The study ran once over all ten images. It took 5.4 h of cold compute, between 1,143 s (portrait-red) and 3,406 s (helmet) per image. Figures: [ground-truth geometry](../figures/study/ground-truth-geometry.png), [hold-out](../figures/study/holdout-public.png), [timing](../figures/study/timing-public.png). Per-image contact sheets are in `docs/figures/study/<image>-sheet.jpg`.

![Ground-truth geometry per variant](../figures/study/ground-truth-geometry.png)

*Figure 1. Ground-truth scores for each geometry variant. Left: F@1 % over the whole surface. Middle: F@1 % on the surface the photo saw. Right: normal consistency there. Each line is one object.*

### 4.1 Geometry

These are means over the four objects with a true shape, at TripoSR resolution 256. Higher is better for all columns except the last two.

| Variant | F@1 % | Front F@1 % | Front normal consistency | Front normal error ° | Chamfer % diag |
|---|---|---|---|---|---|
| raw TripoSR | 0.360 | 0.449 | 0.767 | 34.7 | 2.77 |
| + Taubin smoothing (2) | 0.359 | 0.450 | 0.771 | 34.5 | 2.84 |
| + relief, ViT-L, 1 subdivision, band 0.02 | 0.364 | 0.459 | 0.770 | 34.3 | 2.83 |
| v1 "full" (2 subdivisions, unseen smoothing) | 0.366 | 0.463 | 0.768 | 34.5 | 2.82 |
| band 0.01 | 0.363 | 0.450 | 0.772 | 34.2 | 2.83 |
| band 0.04 | 0.376 | 0.491 | 0.772 | 34.1 | 2.77 |
| band 0.08 | 0.377 | 0.499 | 0.774 | 33.9 | 2.69 |
| band 0.25 | 0.391 | 0.498 | 0.772 | 34.1 | 2.52 |
| strength 0.5 | 0.359 | 0.449 | 0.777 | 33.8 | 2.85 |
| strength 1.5 | 0.376 | 0.491 | 0.761 | 35.1 | 2.77 |
| no coarse smoothing | 0.368 | 0.465 | 0.766 | 34.6 | 2.82 |
| unseen smoothing 10 / 25 | 0.363 / 0.364 | 0.454 / 0.456 | 0.770 / 0.772 | 34.2 / 34.0 | 2.81 / 2.82 |

Findings:

1. **The default band of 0.02 was too narrow.** It replaced only very fine relief, which is where MoGe-2 and TripoSR are both weakest. Bands of 0.04–0.08 let MoGe-2 also correct medium-scale shape, such as the helmet panels and the monkey's brow and ears.
2. **A band of 0.25 depends on the object.**
   - Helmet: front F@1 % improves from 0.516 to 0.678.
   - Monkey: whole-surface F@1 % improves from 0.384 to 0.445.
   - Bunny: front F@1 % falls from 0.429 to 0.363. With the band this wide, MoGe-2's affine-only fit flattens the bunny's rounded body.

   We found no image statistic that predicts which case applies. The fit residual is about the same for bunny (0.043) and monkey (0.052). So 0.25 is offered only as an explicit option for hard-surface subjects.
3. **More strength is not more accuracy.** Strength 1.5 raises F but lowers normal consistency, because it exaggerates relief.
4. **Resolution 320 against 256 makes no measurable difference.**

   | Object | F@1 % at 256 | F@1 % at 320 |
   |---|---|---|
   | armadillo | 0.295 | 0.291 |
   | bunny | 0.399 | 0.398 |
   | helmet | 0.375 | 0.392 |
   | monkey | 0.394 | 0.397 |

   Resolution 320 costs 1.4–2.3× the extraction time and up to 22 GB of peak memory.

### 4.2 Texture

These are means over all ten images, measured from the input camera.

| Texture | PSNR dB | SSIM | Atlas time s (median) |
|---|---|---|---|
| TripoSR vertex colours | 17.16 | 0.457 | – |
| photo 2048 | 31.00 | 0.893 | 58 |
| photo 4096 | 30.90 | 0.892 | 65 |
| photo + L1 synthesis | 31.05 | 0.894 | 58 + 130 |
| photo + adversarial synthesis | 30.80 | 0.892 | 58 + 208 |

- **Projection is the single biggest quality gain in the system:** +13.8 dB over vertex colours.
- **4096 against 2048 is equal at a 512 px evaluation size.** 4096 only matters for close-up renders. It costs about 7 s more atlas time and 4× the texture memory.
- **Synthesis does not change the front,** as intended. It only adds texture to the views the camera did not see.
- **Weak case: the hamburger** (19.7 dB). TripoSR's silhouette covers only 60 % of the photo's (IoU 0.60), so the plate and bun edges are missing in the geometry and cannot receive texture.

### 4.3 Adversarial hold-out

![Hold-out results](../figures/study/holdout-public.png)

*Figure 2. Hold-out test on the seven public images. Left: fidelity (PSNR). Middle: high-frequency energy against the photo's (1 = matched). Right: patch-statistics distance (lower = more photo-like).*

These are means over ten images, scored on the held-out 35 % of the seen surface.

| Method | PSNR dB | SSIM | HF ratio | Patch SWD | Lowest SWD on |
|---|---|---|---|---|---|
| TripoSR colours (tone-fitted) | 16.75 | 0.49 | 0.56 | 22.4 | 3 / 10 |
| L1 generator | 16.33 | 0.44 | 0.60 | 21.8 | 1 / 10 |
| L1 + adversarial | 15.54 | 0.38 | 0.97 | 17.3 | 6 / 10 |

This is the perception–distortion trade-off described by Blau and Michaeli (2018):

- The adversarial generator restores the right amount and kind of fine detail: HF ratio 0.56 → 0.97, SWD −23 %.
- That detail is not at the right pixels, which lowers PSNR by 1.2 dB.

On the chair, the cat and portrait-red, even the adversarial patch statistics were worse than TripoSR's own colours. Fur, thin chair legs and saturated coloured light are not learnable from a few tens of thousands of training pixels in 600 iterations. The L1-only generator beat TripoSR's colours on PSNR only for armadillo (+2.2 dB), portrait-night (+0.5 dB) and monkey (+0.1 dB).

Conclusion: synthesis is useful for renders, where plausible texture on the hidden side reads better than smooth colour. It is not useful where faithfulness matters. It is off by default, and its output stays labelled generative in the texture metadata.

### 4.4 Cost

The table below shows one image at TripoSR resolution 256, cold, on a 12-core CPU. Ranges are across the ten images.

| Step | Time |
|---|---|
| TripoSR preprocess + inference | 18–28 s |
| TripoSR marching-cubes extraction | 62–763 s; grows with occupied volume and is the dominant cost |
| MoGe-2 ViT-L at 1600 px | 27–45 s |
| relief, 2 subdivisions (v6/final code, band 0.08) | 37–69 s |
| UV atlas at 4096 | 29–137 s |
| adversarial synthesis | 204–216 s (L1 only: 127–160 s) |

These are the timings from the study harness. End to end through `yor reconstruct --profile high-fidelity`, the personal photos took:

| Image | Total | Reconstruction | Detail transfer | Export, including the 4096 texture bake |
|---|---|---|---|---|
| cat | 1,580 s | 507 s | 207 s | 744 s (atlas alone 632 s) |
| portrait-red | 755 s | 326 s | 181 s | 180 s |
| portrait-night | 742 s | 336 s | 189 s | 152 s |

## 5. Iterating on the relief stage

Contact sheets of the personal photos showed two visible defects in v1:

- dark cracks along hair and whisker edges (cat, portraits);
- a fine grid of creases in clay renders of the faces.

Each hypothesis was tested in isolation with `scripts/single_view_iterate.py`, on cached TripoSR and MoGe-2 outputs, against the four true shapes. Each test took 1–5 min instead of hours. All rows use 2 subdivisions, unseen smoothing 10 and band 0.08. Values are means over the four objects.

| Version | Change | Front F@1 % | Front normal consistency | Kept? |
|---|---|---|---|---|
| v1 (study) | band 0.08 at 1 subdivision | 0.499 | 0.774 | baseline |
| v2-target | sample the smooth target depth and subtract each vertex's own distance (v1 sampled a precomputed change field) | helmet: 0.544 → 0.634 at band 0.02 | helmet 0.822 | yes |
| v3-cubic | bicubic instead of bilinear depth resampling | worse (helmet 0.662 → 0.585, bunny 0.433 → 0.415) | ≈ | **no, reverted** |
| v4-normals | judge camera-facing on normals smoothed over 12 rings | 0.481 | 0.781 | yes |
| v5-detailblur | blur the detail layer in relief-grid pixels | 0.475 | 0.781 | **no, reverted** |
| v6-native | blur MoGe-2 depth by σ = 3 of its own pixels before resampling | 0.494 | **0.783** | yes = **final** |

What each change fixes, and why:

- **v2: target sampling.** v1 sampled a change field that was a pixel-grid copy of the terraced TripoSR depth. Bilinear sampling across a terrace step leaves a residual step on the mesh. Sampling the smooth target and subtracting the vertex's own exact distance removes that error.
- **Soft jump handling.** This shipped together with v2. v1 set the weight to zero at every pixel where the detail exceeded 6 MAD. Neighbouring vertices then moved by very different amounts, which produced the cracks. Now the detail is tanh-limited and the weight fades over a blurred, eroded mask.
- **v4: smoothed facing normals.** On a terraced mesh, vertices on a terrace riser have sideways normals, so the facing test gave them near-zero weight. They stayed on the terrace while their neighbours moved. Smoothing the normals before the test fixes this.
- **v6: native-resolution blur.** MoGe-2's output has a faint periodic ripple, about 12 px in its own resolution (plausibly its ViT patch grid). Once the depth becomes relief, the ripple appears as a waffle pattern in shading. Blurring in the depth map's own pixels removes it regardless of how the crop is scaled. Blurring in relief-grid pixels (v5) did not, and it softened real detail.

**Final code, all ten images, three band widths** (`final` tag in `iterations.json`; ground-truth means):

| Band | F@1 % | Front F@1 % | Front normal consistency | Front normal error ° | Chamfer % | Relief time s (mean) |
|---|---|---|---|---|---|---|
| 0.02 | 0.366 | 0.457 | 0.779 | 33.4 | 2.80 | 29 |
| **0.08 (default)** | 0.375 | **0.494** | **0.783** | **33.0** | 2.66 | 48 |
| 0.25 | **0.383** | 0.480 | 0.776 | 33.6 | **2.53** | 227 |
| *raw TripoSR, for reference* | 0.360 | 0.449 | 0.767 | 34.7 | 2.77 | – |

On the seen surface, the final default improves on raw TripoSR in every column:

| Metric | Raw TripoSR | Final default | Change |
|---|---|---|---|
| Front F@1 % | 0.449 | 0.494 | +10 % relative |
| Front normal consistency | 0.767 | 0.783 | +0.016 |
| Front normal error | 34.7° | 33.0° | −1.7° |

Band 0.25 is best on whole-surface F and Chamfer, but worse on the seen surface and 4–5× slower. So 0.08 stays the default.

**Remaining visible artefact.** A faint horizontal banding is still visible in grey clay renders of the portraits. A vertex-level check on portrait-night showed that visible vertices land on the target depth with median error below $10^{-15}$ (99th percentile 0.03, at relief-weight borders). So the banding is in the target depth itself, from MoGe-2, and not in the mesh construction. It disappears under texture.

## 6. Personal photos: outcome

These are end-to-end `high-fidelity` jobs with the final code, at 1.08–1.76 M faces with a 4096² texture. The renders are in `docs/research/private/<image>-glb.jpg` and are not committed.

| | cat | portrait-red | portrait-night |
|---|---|---|---|
| Silhouette IoU against the photo | 0.892 | 0.885 | 0.883 |
| Texture PSNR / SSIM from the input view (study, 2048) | 35.4 / 0.93 | 30.5 / 0.91 | 31.7 / 0.88 |
| Vertex-colour PSNR, before | 21.6 | 11.5 | 18.6 |
| Texels from the photo | 40 % | 29 % | 30 % |
| Estimated height (MoGe-2 metric) | 0.47 m (plausible) | 1.15 m (too large) | 1.92 m (too large) |

Observations:

- **Front and up to about 45°:** photographic texture and relief taken from the photo. Glasses rims, lips, nose, collar and fur pattern are carried by geometry as well as texture.
- **Past about 60°:** the surface is generative. On the portraits, TripoSR's hair and the back of the head are smooth, plausible volumes with tone-matched colour. On the cat, TripoSR's colour field shows a faint mirrored face on the back. This is a known behaviour of triplane colour prediction. YOR does not remove it, because doing so would invent texture.
- **Metric scale from a single selfie is unreliable.** MoGe-2 misjudges the absolute distance of close-up faces. The scale is labelled `metricCalibrated: false`. Rescale in your DCC tool, or use a fiducial marker in multi-view mode.

## 7. Limitations

1. **TripoSR bounds overall accuracy.** Whole-surface F@1 % stays between 0.31 and 0.44 whatever post-processing is applied. The back of every object is a generative guess.
2. **MoGe-2 is fitted to TripoSR only up to an affine transform.** Wide bands can flatten rounded objects (bunny).
3. **Hair, fur and whiskers** are thin depth discontinuities. They are faded out, not reconstructed.
4. **Four ground-truth objects** is a small sample. Differences under about 0.01 F should be treated as noise. ICP alignment from 15 seeds is deterministic, but it is sensitive to large shape errors.
5. **CPU only.** TripoSR extraction time varies 10× with the occupied volume. The study ran with other work idle; the iteration runs overlapped with nothing heavy.
6. **The synthesis hold-out tests interpolation within the seen surface** (a column split), not true novel views, for which no ground truth exists from one photo.

## 8. Reproducing

```bash
# full study (about 6 h CPU); personal images are passed by path and never uploaded
.venv/Scripts/python.exe scripts/single_view_study.py --resolutions 256,320 --iterations 600 --image cat=PATH ...
# geometry-only iteration with the current relief code (minutes)
PYTHONPATH="scripts;." .venv/Scripts/python.exe scripts/single_view_iterate.py --tag my-change --variants full-b08
# figures and tables
.venv/Scripts/python.exe scripts/single_view_report.py
# end-to-end job
.venv/Scripts/yor.exe reconstruct -i photo.jpg --mode single-view --profile high-fidelity -o runs/personal
```

## References

- Tochilkin, D. et al. *TripoSR: Fast 3D Object Reconstruction from a Single Image.* 2024.
- Wang, R. et al. *MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images.* 2025 (MoGe-2 weights).
- Young, J. *xatlas.* 2018.
- Taubin, G. *A Signal Processing Approach to Fair Surface Design.* SIGGRAPH 1995.
- Isola, P. et al. *Image-to-Image Translation with Conditional Adversarial Networks* (PatchGAN). CVPR 2017.
- Miyato, T. et al. *Spectral Normalization for Generative Adversarial Networks.* ICLR 2018.
- Blau, Y. and Michaeli, T. *The Perception-Distortion Tradeoff.* CVPR 2018.
- Wang, Z. et al. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE TIP 2004.
- Knapitsch, A. et al. *Tanks and Temples* (F-score protocol). SIGGRAPH 2017.
