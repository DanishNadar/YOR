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

`measuredOnly()` keeps only the observed codes. Applying a similarity transform rotates the covariances: Σ' = s² R Σ Rᵀ.

## Cameras

Poses are world-to-camera, x_c = R x_w + t, with centre C = −Rᵀt in OpenCV axes.

Alignment uses Umeyama similarity: minimise Σ‖y_i − (sRx_i + t)‖². `robustSimilarity` adds RANSAC over minimal 3-point sets, then re-estimates on the inliers.

## Frame anomaly detection (`yor/anomaly`)

**Features.** Each frame t has a feature vector z_t:

- quality (8): log Laplacian variance, log Tenengrad, brightness, contrast, under- and over-exposed fractions, 8×8 blockiness, noise
- semantic: landmark residual and visibility, expression change
- fiducial: detection count and reprojection
- geometric: reprojection error, registered-observation count, viewpoint change
- motion: photometric change to the previous frame

**Viewpoint conditioning.** Each feature column is regressed on the viewpoint change Δθ_t with Huber IRLS, and the residual is kept. This means a large viewpoint change alone is not counted as anomalous (`conditionOnViewpoint`).

**Detectors.**
- Heuristic rules give a summed violation magnitude and readable reasons.
- Mahalanobis distance: A_t = √((z_t − μ)ᵀ Σ⁻¹ (z_t − μ)), with Σ from MinCovDet (or Ledoit–Wolf when there are few samples).
- Isolation Forest gives its usual anomaly score.

Each detector's scores are normalised against the sequence as max(0, (s − P50) / (P95 − P50)), then combined with weights (`combineScores`).

**Temporal model.** A GRU predicts z_t from (z_{t−w}, …, z_{t−1}). The score is

A_t = ‖ẑ_t − z_t‖² + λ E_geom,t

where ẑ_t is the prediction and z_t the observed frame (`GruForecaster`). The first w frames are not scored.

**Weights.**
- Soft: w_t = exp(−λ A_t).
- Hard: frames above a threshold get w_t = 0.
- Regional: w_tj = q_t · v_tj · exp(−λ A_tj), over a 4×4 grid. A_tj is the median residual against phase-correlation-aligned temporal neighbours, which compensates for camera pan (`analyzeRegions`).

## Adaptive keyframe utility (`selectKeyframes`)

Selection is greedy. At each step the frame with the largest marginal utility is added:

U_t = α Q_t + β C_t + γ G_t − δ A_t − η R_t (− κ cost_t)

| Term | Meaning |
|---|---|
| Q_t | quality |
| C_t | marginal view-sphere coverage (Fibonacci bins within 12°); embedding novelty is used when there are no poses |
| G_t | baseline gain, saturating at 20° |
| A_t | normalised anomaly |
| R_t | redundancy with the selected set (cosine similarity of embeddings) |

Selection stops when U_t < `minUtility` and at least `minCount` frames are selected, or when `maxCount` is reached. The `uniform` mode is the ablation baseline.

## GIY proxy (`computeGiyProxy`) — not entropy

GIY_proxy = [ w_c ΔCoverage + w_r ΔResidual_rel + w_p ΔPoseUncertainty_rel + w_d ΔDepthConsistency + w_k log(1+ΔCorrespondences)/log(1+10⁵) ] / C_norm

- The default weights are w_c = 1 and all others 0.5.
- C_norm is runtime, memory, storage and observation count, each normalised by a reference budget.

This is a heuristic proxy for H(G) − H(G | I_S). It is not a measured entropy. Every artifact sets `isProxy: true` and carries this definition.

## Fusion (`yor/fusion`)

**Weighted.** P̂_j = Σ_i w_ij P_ij / Σ_i w_ij, with

w_ij = confidence · quality · visibility · cos(view angle) · anomaly reliability.

**Information form (independent Gaussians).** Σ̂⁻¹ = Σ_i Σ_i⁻¹ and μ̂ = Σ̂ Σ_i Σ_i⁻¹ μ_i.

**Covariance intersection (unknown cross-correlation).** Σ̂⁻¹ = Σ_i ω_i Σ_i⁻¹ with ω on the simplex, chosen by projected gradient to minimise tr Σ̂.

**Correlation-aware fusion.** With equal pairwise correlation ρ, the effective count is n_eff = n / (1 + (n−1)ρ). Frames from overlapping video therefore do not shrink the uncertainty as if they were independent.

**Weighted TSDF (`TsdfVolume`).** Each evidence channel (measured, monocular, generative) has its own weight grid. A depth sample with weight w updates the voxel distance as

D ← (W D + w d̃) / (W + w), with W ← W + w

where d̃ = min(1, sdf/τ). Samples with sdf < −τ are skipped. The voxel size is chosen from scene bounds under a memory budget.

Marching cubes runs on voxels whose total weight is at least `minFusedWeight`. Faces touching an unobserved voxel are dropped, so no surface is invented in unseen space.

Vertex provenance comes from the dominant channel. Confidence is W / (W + 1).

**Adaptive evidence–prior objective (`fuseEvidenceWithPrior`).**

min_D Σ_x α(x)(D − D_obs)² + (1 − α(x))(D − D_prior)² + λ_g‖∇D‖² + λ_t(D − D_prev)²

with α(x) = W(x) / (W(x) + W_½) / (1 + s·σ(x)). The problem is solved by Jacobi iteration on the grid. Evidence dominates where observations are strong; the prior fills in elsewhere.

**Joint objective (`fusion/objective.py`).**

L_total = λ_rep L_rep + λ_fid L_fid + λ_geo L_geo + λ_t L_t, where:

- L_rep = Σ w ρ(‖x − π(K, R, t, X)‖²)
- L_fid = Σ_i Σ_j w_ij ρ(‖f_ij − π(K_i, R_i, t_i, F_j)‖²)
- ρ is Cauchy: ρ(s) = c² log(1 + s/c²)

It is optimised with Adam over axis-angle rotations, translations and points.

## Metric scale from fiducials (`yor/fiducials`)

1. Corners of AprilTag 36h11 markers are detected with pupil-apriltags and reordered to TL, TR, BR, BL.
2. Each corner seen in two or more registered views is triangulated by linear DLT.
3. Every marker contributes four edges and two diagonals with known lengths (L and L√2). Each gives s = d_phys / ‖F_a − F_b‖.
4. The scale estimate is the median of these s values, with MAD as its uncertainty.
5. The estimate is *reliable* when there are at least 3 constraints and the relative MAD is below 2%.

Single-image marker pose uses IPPE_SQUARE.

## Layered occlusion completion (`yor/reconstruction/pointmap.py`)

Scene mode adds a labelled background layer behind foreground objects:

1. Background depth B is the greyscale morphological closing of the depth map: kernel 0.6 × the longer side, computed at 256 px, with replicated borders. Closing fills near "valleys" narrower than the kernel and leaves monotone ramps (floors, walls) unchanged.
2. Occluder pixels satisfy B > d(1 + 0.04) and belong to a connected component that touches a depth jump between two valid pixels, with an area of at least 0.2% of the image.
3. A pixel is filled only when observed background lies on both sides of it along its row or its column (interpolation, never extrapolation).
4. Layer vertices sit at B along each pixel ray, with Telea-inpainted colour, provenance `INTERPOLATED` and confidence 0.1. The result is exported as `scene_surface_completed`; `scene_surface` stays visible-only.

## Photo-projected texture (`yor/reconstruction/texture.py`)

Single-view meshes keep TripoSR's per-vertex colours, which are smooth at roughly 55k vertices. At export, a UV texture is baked instead:

1. xatlas parametrises the mesh (one chart-growing pass, cost cap 8, 2-texel padding) into an atlas of side S: 1024, 2048 or 4096 by profile. Face order is preserved, so every texel inherits a face index and barycentrics (b₀, b₁, b₂) from a rasterised face-id map.
2. Each texel's 3D point X = Σ bᵢ Vᵢ is projected through TripoSR's conditioning camera: position (1.9, 0, 0), looking at the origin, up +z, vertical FOV 40°, with image right = +y. Positions are divided by the stored MoGe scale first. Against the stored vertex colours, this convention correlates at r = 0.87; a mirrored convention does not.
3. The photo weight is w = s(n·v; 0.1, 0.45) · s(Σ bᵢ·seenᵢ; 0.5, 1) · M(x), where s is smoothstep, n·v is facing toward the camera, seenᵢ marks `MONOCULAR_ESTIMATED` vertices (ray-cast visibility), and M is the eroded, blurred foreground mask sampled at the projection.
4. Texel colour = w · photo(x) + (1 − w) · (g ⊙ c + o), where c is the interpolated vertex colour and (g, o) is a per-channel least-squares gain and offset fitted on texels with w > 0.8. The unseen side is therefore the model's colour field, brought to the photo's tone, never photo pixels.
5. Twelve passes of 3×3 averaging dilation fill the atlas gutter, so filtering never samples empty texels.

Geometry provenance is unchanged: a textured `GENERATIVE` back is still generative. `singleViewConsistency` (`yor/evaluation/photometric.py`) ray-casts the result from the input camera (Open3D) and reports silhouette IoU against the foreground mask, plus PSNR and SSIM over the eroded foreground. Because the texture is projected from that same photo, these colour scores measure fidelity on the seen side only.

## Dense stereo on CPU (`yor/reconstruction/dense.py`)

1. Stereo pairs are chosen by preferred triangulation angle (8°) and overlap.
2. Each pair is rectified with `stereoRectify`, with zero distortion.
3. SGBM runs over a disparity range set from the 2nd–98th percentiles of the sparse SfM depths, capped by image width.
4. Depth is triangulated as Z = f·B/d, with flip and orientation taken from the rectified source centre.
5. Views are consistency-filtered: a pixel is rejected only where neighbour depths conflict.
6. Each view is checked against sparse points, then integrated into the TSDF.

## Dynamic reconstruction (`yor/reconstruction/dynamic.py`)

For each frame:

1. MoGe-2 produces a point map.
2. DIS optical flow links pixels to the previous frame.
3. A robust 3D similarity (RANSAC Umeyama) on the flow-linked point pairs gives relative camera motion and relative scale. These are chained into a world frame.
4. Points whose residual exceeds a threshold relative to the inlier spread are labelled dynamic.

The output is G(x, y, z, t): `geometry_sequence.npz` holds positions, timestamps, dynamic labels and colours. Static points also accumulate into a background cloud.

## Evaluation metrics (`yor/evaluation/metrics.py`)

| Metric | Definition |
|---|---|
| Chamfer L1/L2 | mean nearest-neighbour distance, both directions |
| F-score@τ | 2PR/(P+R), with precision and recall at threshold τ |
| Normal consistency | mean \|n_a · n_b\| over nearest pairs |
| Completeness | fraction of reference points within τ |
| Pose error | rotation angle and translation error, after similarity alignment |
| Depth error | AbsRel, RMSE, δ<1.25 |
| Temporal consistency | mean frame-to-frame displacement of static points |

`compareToReference` aligns the reconstruction to the reference with scale-aware ICP before measuring.
