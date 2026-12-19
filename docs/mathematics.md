# Mathematics

This page lists the formulas as the code implements them. Function names point to the implementation.

## Geometry representation

Every geometry is a `GeometryBundle` (`yor/core/representation.py`). It holds positions, optional faces, and per-element attributes: `colors`, `normals`, `confidence`, `uncertainty`, `covariance` (6 packed values), `observationCount`, `provenance`, `timestamp`.

`provenance` is a `uint8` code:

| Code | Name | Counts as observed? |
|---|---|---|
| 0 | TRIANGULATED | yes |
| 1 | MULTIVIEW_ESTIMATED | yes |
| 2 | MONOCULAR_ESTIMATED | no |
| 3 | FIDUCIAL_CONSTRAINED | yes |
| 4 | GENERATIVE | no |
| 5 | INTERPOLATED | no |
| 6 | EXTRAPOLATED | no |
| 7 | REPAIR_GENERATED | no |
| 255 | UNKNOWN | no |

`measuredOnly()` keeps only the observed codes. Applying a similarity transform $(s, R, t)$ rotates and scales the covariances:

$$
\Sigma' = s^2 R\,\Sigma\,R^\top .
$$

## Cameras

Poses are world-to-camera in OpenCV axes:

$$
\mathbf{x}_c = R\,\mathbf{x}_w + \mathbf{t}, \qquad C = -R^\top \mathbf{t}.
$$

Alignment uses the Umeyama similarity:

$$
(s^{\ast}, R^{\ast}, \mathbf{t}^{\ast}) = \operatorname*{arg\,min}_{s,\,R,\,\mathbf{t}} \sum_i \bigl\lVert \mathbf{y}_i - (s R\,\mathbf{x}_i + \mathbf{t}) \bigr\rVert^2 .
$$

`robustSimilarity` adds RANSAC over minimal 3-point sets, then re-estimates on the inliers.

## Frame anomaly detection (`yor/anomaly`)

**Features.** Each frame $t$ has a feature vector $\mathbf{z}_t$:

- quality (8): log Laplacian variance, log Tenengrad, brightness, contrast, under- and over-exposed fractions, $8\times8$ blockiness, noise
- semantic: landmark residual and visibility, expression change
- fiducial: detection count and reprojection
- geometric: reprojection error, registered-observation count, viewpoint change
- motion: photometric change to the previous frame

**Viewpoint conditioning.** Each feature column is regressed on the viewpoint change $\Delta\theta_t$ with Huber IRLS, and the residual is kept. This means a large viewpoint change alone is not counted as anomalous (`conditionOnViewpoint`).

**Detectors.**
- Heuristic rules give a summed violation magnitude and readable reasons.
- Mahalanobis distance, with $\Sigma$ from MinCovDet (or Ledoit–Wolf when there are few samples):

  $$
  A_t = \sqrt{(\mathbf{z}_t - \boldsymbol{\mu})^\top \Sigma^{-1} (\mathbf{z}_t - \boldsymbol{\mu})}
  $$

- Isolation Forest gives its usual anomaly score.

Each detector's scores are normalised against the sequence, then combined with weights (`combineScores`):

$$
\hat{s} = \max\!\left(0,\ \frac{s - P_{50}}{P_{95} - P_{50}}\right).
$$

**Temporal model.** A GRU predicts $\mathbf{z}_t$ from $(\mathbf{z}_{t-w}, \dots, \mathbf{z}_{t-1})$ (`GruForecaster`). The score is

$$
A_t = \lVert \hat{\mathbf{z}}_t - \mathbf{z}_t \rVert^2 + \lambda\, E_{\mathrm{geom},t},
$$

where $\hat{\mathbf{z}}_t$ is the prediction and $\mathbf{z}_t$ the observed frame. The first $w$ frames are not scored.

**Weights.**
- Soft: $w_t = e^{-\lambda A_t}$.
- Hard: frames above a threshold get $w_t = 0$.
- Regional, over a $4\times4$ grid of cells $j$ (`analyzeRegions`): $w_{tj} = q_t\, v_{tj}\, e^{-\lambda A_{tj}}$. Here $A_{tj}$ is the median residual against phase-correlation-aligned temporal neighbours, which compensates for camera pan.

## Adaptive keyframe utility (`selectKeyframes`)

Selection is greedy. At each step the frame with the largest marginal utility is added:

$$
U_t = \alpha Q_t + \beta C_t + \gamma G_t - \delta A_t - \eta R_t \;\bigl(-\,\kappa\,\mathrm{cost}_t\bigr)
$$

| Term | Meaning |
|---|---|
| $Q_t$ | quality |
| $C_t$ | marginal view-sphere coverage (Fibonacci bins within 12°); embedding novelty is used when there are no poses |
| $G_t$ | baseline gain, saturating at 20° |
| $A_t$ | normalised anomaly |
| $R_t$ | redundancy with the selected set (cosine similarity of embeddings) |

Selection stops when $U_t <$ `minUtility` and at least `minCount` frames are selected, or when `maxCount` is reached. The `uniform` mode is the ablation baseline.

## GIY proxy (`computeGiyProxy`) — not entropy

$$
\mathrm{GIY}_{\text{proxy}} = \frac{w_c\,\Delta\text{Coverage} + w_r\,\Delta\text{Residual}_{\text{rel}} + w_p\,\Delta\text{PoseUncertainty}_{\text{rel}} + w_d\,\Delta\text{DepthConsistency} + w_k \dfrac{\log(1 + \Delta\text{Correspondences})}{\log(1 + 10^5)}}{C_{\text{norm}}}
$$

- The default weights are $w_c = 1$ and all others $0.5$.
- $C_{\text{norm}}$ is runtime, memory, storage and observation count, each normalised by a reference budget.

This is a heuristic proxy for $H(G) - H(G \mid I_S)$. It is not a measured entropy. Every artifact sets `isProxy: true` and carries this definition.

## Fusion (`yor/fusion`)

**Weighted.**

$$
\hat{P}_j = \frac{\sum_i w_{ij} P_{ij}}{\sum_i w_{ij}}, \qquad w_{ij} = \text{confidence} \cdot \text{quality} \cdot \text{visibility} \cdot \cos(\text{view angle}) \cdot \text{anomaly reliability}.
$$

**Information form (independent Gaussians).**

$$
\hat{\Sigma}^{-1} = \sum_i \Sigma_i^{-1}, \qquad \hat{\boldsymbol{\mu}} = \hat{\Sigma} \sum_i \Sigma_i^{-1} \boldsymbol{\mu}_i .
$$

**Covariance intersection (unknown cross-correlation).** With $\boldsymbol{\omega}$ on the simplex, chosen by projected gradient to minimise $\operatorname{tr}\hat{\Sigma}$:

$$
\hat{\Sigma}^{-1} = \sum_i \omega_i\, \Sigma_i^{-1} .
$$

**Correlation-aware fusion.** With equal pairwise correlation $\rho$, the effective count is

$$
n_{\text{eff}} = \frac{n}{1 + (n - 1)\rho} .
$$

 Frames from overlapping video therefore do not shrink the uncertainty as if they were independent.

**Weighted TSDF (`TsdfVolume`).** Each evidence channel (measured, monocular, generative) has its own weight grid. A depth sample with weight $w$ updates the voxel distance $D$ and weight $W$ as

$$
D \leftarrow \frac{W D + w \tilde{d}}{W + w}, \qquad W \leftarrow W + w, \qquad \tilde{d} = \min\!\left(1, \frac{\mathrm{sdf}}{\tau}\right).
$$

Samples with $\mathrm{sdf} < -\tau$ are skipped. The voxel size is chosen from scene bounds under a memory budget.

Marching cubes runs on voxels whose total weight is at least `minFusedWeight`. Faces touching an unobserved voxel are dropped, so no surface is invented in unseen space.

Vertex provenance comes from the dominant channel. Confidence is $W / (W + 1)$.

**Adaptive evidence–prior objective (`fuseEvidenceWithPrior`).**

$$
\min_D \sum_{\mathbf{x}} \alpha(\mathbf{x}) \bigl(D - D_{\text{obs}}\bigr)^2 + \bigl(1 - \alpha(\mathbf{x})\bigr)\bigl(D - D_{\text{prior}}\bigr)^2 + \lambda_g \lVert \nabla D \rVert^2 + \lambda_t \bigl(D - D_{\text{prev}}\bigr)^2,
$$

$$
\alpha(\mathbf{x}) = \frac{W(\mathbf{x})}{W(\mathbf{x}) + W_{1/2}} \cdot \frac{1}{1 + s\,\sigma(\mathbf{x})} .
$$

 The problem is solved by Jacobi iteration on the grid. Evidence dominates where observations are strong; the prior fills in elsewhere.

**Joint objective (`fusion/objective.py`).**

$$
\mathcal{L}_{\text{total}} = \lambda_{\text{rep}} \mathcal{L}_{\text{rep}} + \lambda_{\text{fid}} \mathcal{L}_{\text{fid}} + \lambda_{\text{geo}} \mathcal{L}_{\text{geo}} + \lambda_t \mathcal{L}_t,
$$

$$
\mathcal{L}_{\text{rep}} = \sum w\, \rho\bigl(\lVert \mathbf{x} - \pi(K, R, \mathbf{t}, X) \rVert^2\bigr), \qquad \mathcal{L}_{\text{fid}} = \sum_i \sum_j w_{ij}\, \rho\bigl(\lVert \mathbf{f}_{ij} - \pi(K_i, R_i, \mathbf{t}_i, F_j) \rVert^2\bigr),
$$

where $\rho$ is the Cauchy loss $\rho(s) = c^2 \log(1 + s / c^2)$.

It is optimised with Adam over axis-angle rotations, translations and points.

## Metric scale from fiducials (`yor/fiducials`)

1. Corners of AprilTag 36h11 markers are detected with pupil-apriltags and reordered to TL, TR, BR, BL.
2. Each corner seen in two or more registered views is triangulated by linear DLT.
3. Every marker contributes four edges and two diagonals with known lengths ($L$ and $L\sqrt{2}$). Each gives $s = d_{\text{phys}} / \lVert F_a - F_b \rVert$.
4. The scale estimate is the median of these $s$ values, with MAD as its uncertainty.
5. The estimate is *reliable* when there are at least 3 constraints and the relative MAD is below 2%.

Single-image marker pose uses IPPE_SQUARE.

## Layered occlusion completion (`yor/reconstruction/pointmap.py`)

Scene mode adds a labelled background layer behind foreground objects:

1. Background depth $B$ is the greyscale morphological closing of the depth map: kernel $0.6\times$ the longer side, computed at 256 px, with replicated borders. Closing fills near "valleys" narrower than the kernel and leaves monotone ramps (floors, walls) unchanged.
2. Occluder pixels satisfy $B > d\,(1 + 0.04)$ and belong to a connected component that touches a depth jump between two valid pixels, with an area of at least 0.2% of the image.
3. A pixel is filled only when observed background lies on both sides of it along its row or its column (interpolation, never extrapolation).
4. Layer vertices sit at $B$ along each pixel ray, with Telea-inpainted colour, provenance `INTERPOLATED` and confidence 0.1. The result is exported as `scene_surface_completed`; `scene_surface` stays visible-only.

## Photo-projected texture (`yor/reconstruction/texture.py`)

Single-view meshes keep TripoSR's per-vertex colours, which are smooth at roughly 55k vertices. At export, a UV texture is baked instead:

1. xatlas parametrises the mesh (one chart-growing pass, cost cap 8, 2-texel padding) into an atlas of side $S \in \{1024, 2048, 4096\}$ by profile. Face order is preserved, so every texel inherits a face index and barycentrics $(b_0, b_1, b_2)$ from a rasterised face-id map.
2. Each texel's 3D point $X = \sum_i b_i V_i$ is projected through TripoSR's conditioning camera: position $(1.9, 0, 0)$, looking at the origin, up $+z$, vertical FOV 40°, with image right $= +y$. Positions are divided by the stored MoGe scale first. Against the stored vertex colours, this convention correlates at $r = 0.87$; a mirrored convention does not.
3. The photo weight is

   $$
   w = s(\mathbf{n}\cdot\mathbf{v};\, 0.1, 0.45)\; s\Bigl(\textstyle\sum_i b_i\, \mathrm{seen}_i;\, 0.5, 1\Bigr)\; M(\mathbf{x}),
   $$

   where $s$ is smoothstep, $\mathbf{n}\cdot\mathbf{v}$ is facing toward the camera, $\mathrm{seen}_i$ marks `MONOCULAR_ESTIMATED` vertices (ray-cast visibility), and $M$ is the eroded, blurred foreground mask sampled at the projection. (Since the face-texture work, visibility is a per-texel depth test; see [research/face-texture.md](research/face-texture.md).)
4. The texel colour is

   $$
   c_{\text{texel}} = w\, I(\mathbf{x}) + (1 - w)\,(\mathbf{g} \odot \mathbf{c} + \mathbf{o}),
   $$

   where $\mathbf{c}$ is the interpolated vertex colour and $(\mathbf{g}, \mathbf{o})$ is a per-channel least-squares gain and offset fitted on texels with $w > 0.8$. The unseen side is therefore the model's colour field, brought to the photo's tone, never photo pixels.
5. Twelve passes of $3\times3$ averaging dilation fill the atlas gutter, so filtering never samples empty texels.

Geometry provenance is unchanged: a textured `GENERATIVE` back is still generative. `singleViewConsistency` (`yor/evaluation/photometric.py`) ray-casts the result from the input camera (Open3D) and reports silhouette IoU against the foreground mask, plus PSNR and SSIM over the eroded foreground. Because the texture is projected from that same photo, these colour scores measure fidelity on the seen side only.

## Eyeglasses rims and frame (`yor/reconstruction/semantics.py`, `glasses.py`)

**Rim tracing (`rimContours`).** Around each eye centre $\mathbf{e}$ with eye width $\ell$, the response is sampled on a polar grid of $N = 120$ angles $\theta_k$ and $64$ radii $r_m \in [0.45\ell,\ 1.8\ell]$:

$$
S_{k,m} = \frac{\mathrm{BH}(L)}{\bar{L}_{\text{face}}}\bigl(\mathbf{e} + r_m \mathbf{u}(\theta_k)\bigr)\cdot\bigl(0.5 + \mathrm{dark}\bigr), \qquad \mathrm{dark} = \operatorname{clip}\!\left(\frac{\bar{L}_{\text{face}} - L}{\bar{L}_{\text{face}}}, 0, 1\right),
$$

where $\mathrm{BH}$ is a black-hat with a disc of diameter $0.3\ell$ and $\bar{L}_{\text{face}}$ the median face luminance. The rim is the closed path $m(\cdot)$ that solves

$$
\max_{m(\cdot)} \sum_{k=1}^{N} S_{k,\,m(k)} - \lambda \sum_{k=1}^{N} \bigl\lvert m(k) - m(k-1) \bigr\rvert, \qquad \lvert m(k) - m(k-1) \rvert \le 3, \quad m(0) \equiv m(N),
$$

with $\lambda = 0.15\,\operatorname{median}_k \max_m S_{k,m}$. Dynamic programming runs over three laps and keeps the middle one, so the path closes. The radius is then smoothed around the loop with a circular Gaussian ($\sigma = 1.5$ bins).

**Frame front (`buildFrameMesh`).** In camera coordinates $(x, y, z)$, the front plane $z = a x + b y + c$ passes through three surface points pushed toward the camera: the nose bridge (landmark 168) by $0.03\,W$ and the outer eye corners (33, 263) by $0.12\,W$, with $W$ the face width between landmarks 234 and 454. The front is the zero level set of

$$
\phi(\mathbf{p}) = \max\!\Bigl( d_{\mathcal{M}}\bigl(\pi(\mathbf{p})\bigr)\,\frac{z}{f},\ \ \bigl\lvert z - (a x + b y + c) \bigr\rvert - \tfrac{t}{2} \Bigr), \qquad t = 0.03\,W,
$$

where $d_{\mathcal{M}}$ is the signed pixel distance to the photo's frame mask, $\pi$ the projection and $f$ the focal length in pixels. The plane moves toward the camera by the 99th percentile of the overlap $z_{\text{plane}} + t/2 + 0.008\,W - z_{\text{head}}$ when that is positive. Marching cubes runs at voxel size $0.003\,W$.

**Ghost frame (`ghostFrameVertices`).** A vertex is a thin sheet when a ray cast inward along $-\mathbf{n}$ leaves the surface within $0.025\,W$. Those vertices, plus one ring, are replaced by the harmonic membrane of their surroundings: $\Delta \mathbf{x} = 0$ on the flagged set, with the other vertices fixed.

## Adversarial texture critic (`yor/evaluation/critic.py`)

For each fill class $g$ (hair, skin, clothing), photo patches $\mathcal{R}_g$ are compared with patches $\mathcal{F}_g$ of unseen surface rendered at nine new azimuths. Each patch has an 11-dimensional feature vector $\boldsymbol{\psi}$. A logistic regression is fitted with five-fold out-of-fold predictions, giving $\mathrm{AUC}_g$. With $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$ the per-feature means and spreads,

$$
\mathrm{gap}_g = \frac{1}{11}\sum_{f} \frac{\lvert \mu^{\mathcal{F}}_{f} - \mu^{\mathcal{R}}_{f} \rvert}{\sigma^{\mathcal{R}}_{f}} + \frac{1}{2}\cdot\frac{1}{11}\sum_{f} \left\lvert \log \frac{\sigma^{\mathcal{F}}_{f}}{\sigma^{\mathcal{R}}_{f}} \right\rvert,
$$

$$
\mathrm{realism}_g = \tfrac{1}{2}\bigl(1 - \operatorname{clip}(2\,\mathrm{AUC}_g - 1, 0, 1)\bigr) + \tfrac{1}{2}\, e^{-\mathrm{gap}_g}.
$$

The critic score is a weighted mean over the available components:

$$
\text{score} = \frac{0.4\, \overline{\mathrm{realism}} + 0.2\, e^{-\varepsilon_{\text{lm}}/0.08} + 0.2\, e^{-\widetilde{\Delta E}/10} + 0.1\, \mathrm{IoU}_{\text{frame}} + 0.1\, \rho_{\text{face}}}{\sum \text{weights present}},
$$

where $\overline{\mathrm{realism}}$ is weighted by patch counts, $\varepsilon_{\text{lm}}$ is the mean landmark error over the inter-ocular distance, $\widetilde{\Delta E}$ the median input-view Lab error, and $\rho_{\text{face}}$ the fraction of $\pm 35^\circ$ views in which MediaPipe finds a face. The bake search (`adversarialBake`) accepts a change only when the score rises by more than $0.005$.

## Dense stereo on CPU (`yor/reconstruction/dense.py`)

1. Stereo pairs are chosen by preferred triangulation angle (8°) and overlap.
2. Each pair is rectified with `stereoRectify`, with zero distortion.
3. SGBM runs over a disparity range set from the 2nd–98th percentiles of the sparse SfM depths, capped by image width.
4. Depth is triangulated as $Z = f B / d$, with flip and orientation taken from the rectified source centre.
5. Views are consistency-filtered: a pixel is rejected only where neighbour depths conflict.
6. Each view is checked against sparse points, then integrated into the TSDF.

## Dynamic reconstruction (`yor/reconstruction/dynamic.py`)

For each frame:

1. MoGe-2 produces a point map.
2. DIS optical flow links pixels to the previous frame.
3. A robust 3D similarity (RANSAC Umeyama) on the flow-linked point pairs gives relative camera motion and relative scale. These are chained into a world frame.
4. Points whose residual exceeds a threshold relative to the inlier spread are labelled dynamic.

The output is $G(x, y, z, t)$: `geometry_sequence.npz` holds positions, timestamps, dynamic labels and colours. Static points also accumulate into a background cloud.

## Evaluation metrics (`yor/evaluation/metrics.py`)

| Metric | Definition |
|---|---|
| Chamfer L1/L2 | mean nearest-neighbour distance, both directions |
| F-score@$\tau$ | $\dfrac{2PR}{P + R}$, with precision $P$ and recall $R$ at threshold $\tau$ |
| Normal consistency | mean $\lvert \mathbf{n}_a \cdot \mathbf{n}_b \rvert$ over nearest pairs |
| Completeness | fraction of reference points within $\tau$ |
| Pose error | rotation angle and translation error, after similarity alignment |
| Depth error | AbsRel, RMSE, $\delta < 1.25$ |
| Temporal consistency | mean frame-to-frame displacement of static points |

`compareToReference` aligns the reconstruction to the reference with scale-aware ICP before measuring.
