# Single-photo reconstruction: best practices

Recommendations from the measured study in [single-view-study.md](single-view-study.md). Every recommendation cites the result it rests on. Settings are `yor reconstruct` options plus an optional `--config overrides.yaml`.

## Quick reference

| Use case | Command | Overrides | Measured time (12-core CPU, cold) |
|---|---|---|---|
| Quick look or thumbnail | `--profile fast --objective visual` | none | 1–3 min |
| Everyday textured model | `--profile balanced --objective visual` | none | 7–13 min |
| Hero render or close-up | `--profile high-fidelity --objective visual` | optionally `texture.synthesis` (see below) | 5 min (512 px example images); 12–26 min (3000 × 4000 photos) |
| Hard-surface object (helmet, product, furniture) | `--profile high-fidelity` | `singleView: {reliefBand: 0.25}` | +3 min over high-fidelity |
| Base mesh for sculpting or rigging | `--profile high-fidelity --objective visual` | `singleView: {reliefStrength: 0.5}` | as high-fidelity |
| 3D print | `--profile high-fidelity --objective fabrication` | none | as high-fidelity, plus watertight repair |

Times come from `configs/experiments/single-view.yaml` (chair and teapot: fast 65–190 s, balanced 448–750 s, high-fidelity 278–294 s) and from the three end-to-end photo jobs (742–1,580 s). On this machine, single runs of the same input varied by up to 2×. Balanced was slower than high-fidelity here because of two slow outliers: one TripoSR extraction and one 422 s mesh-validation step. That is noise, not a property of the profile.

## Capturing the photo

The study's best and worst inputs show what matters.

1. **One subject, fully in frame, with clear separation from the background.**
   - The cat scored a silhouette IoU of 0.89 and texture PSNR of 35.4 dB.
   - The hamburger on a plate scored IoU 0.60 and 19.7 dB. TripoSR dropped the plate rim and bun edges, and missing geometry cannot receive texture.
2. **Even, neutral light.** Strong coloured light gets baked into the texture.
   - Portrait-red's TripoSR colours had to be tone-corrected by a gain of 1.7 on green and blue. It had the lowest vertex-colour score: 11.5 dB.
   - The photo projection still reached 30.5 dB, but the red cast stays in the texture.
3. **Resolution.** 1–4 MP is plenty: TripoSR sees 512 px and MoGe-2 sees 1600 px. A 554 × 1233 photo (portrait-red) worked. A 3000 × 4000 photo is downscaled anyway.
4. **Show the side you care about.** Only the camera-facing surface gets measured relief and photographic texture. That is 29–44 % of texels in the study. Everything else is generative and labelled as such.
5. **Avoid extreme wide-angle close-ups of faces** if you need real-world size. Metric scale from a selfie was wrong by 2–4× (portraits: 1.15 m and 1.92 m tall). The geometry is fine, but rescale it in your tool.

## Settings and why

### Relief band (`singleView.reliefBand`)

The band sets how much shape MoGe-2 may correct, as a fraction of the image.

| Band | When | Evidence (means over four objects with a known true shape) |
|---|---|---|
| 0.02 | conservative; organic subjects where MoGe-2 is unreliable | front F@1 % 0.457; fastest (29 s) |
| **0.08 (default)** | general use | best front F@1 % (0.494) and best normal consistency (0.783) |
| 0.25 | hard-surface objects with large panels | helmet front F@1 % 0.678 against 0.643 at 0.08. Hurts rounded objects (bunny 0.363 against 0.433). 227 s |

### Relief strength (`singleView.reliefStrength`)

- **Keep 1.0.**
- 1.5 exaggerates relief: front F rises a little, but normal error grows from 33.9° to 35.1°.
- 0.5 gives a calmer surface with the best normal consistency in the v1 study (0.777), but less detail. Use it for meshes you will sculpt over.

### Subdivisions (`singleView.subdivisions`)

Each level is ×4 faces.

| Level | Faces | Use |
|---|---|---|
| 0 | about 0.1–0.2 M | preview |
| 1 | about 0.5–0.8 M | fine for screens |
| 2 (high-fidelity) | 1–3 M | relief needs this density to show fine features (glasses rims, lips, collar). Decimate afterwards if needed |

### TripoSR resolution (`triposr.resolution`)

- **Use 256.**
- 320 gave no measurable accuracy gain: whole-surface F@1 % moved by between −0.004 and +0.017. It cost 1.4–2.3× extraction time and up to 22 GB peak memory.
- `research` keeps 320 only for comparison.

### Texture size (`texture.size`)

- 2048 and 4096 are identical at screen sizes: 31.0 against 30.9 dB.
- Use 4096 only for close-up renders or print-resolution turntables. It costs about 7 s more atlas time and 4× the texture memory.

### Adversarial synthesis (`texture.synthesis`)

**Off by default. Turn it on only for renders.**

```yaml
texture:
  synthesis: { enabled: true, adversarial: true, iterations: 600 }
```

What it does well:
- Puts photo-like fine texture on the hidden side.
- High-frequency energy against the photo: 0.97 (1 = matched), against 0.56 for TripoSR's colours.
- Most photo-like patch statistics on 6 of 10 images.

What it costs:
- It is less faithful: −1.2 dB PSNR on held-out surface, and worse on 9 of 10 images.
- About 3.5 min extra.
- It made fur, thin structures and strongly coloured light worse (cat, chair, portrait-red).

The texture metadata records that synthesis ran. Never use it when the hidden side must be measured, for example for fitting or measurement.

`adversarial: false` (L1 only) is a cheaper middle ground at about 2 min. On average it was slightly less faithful than leaving synthesis off (−0.4 dB on held-out surface), with little visible gain.

## By use case

### Rendering (turntables, stills)

- Use high-fidelity with band 0.08 and a 4096 texture.
- Optionally turn on adversarial synthesis, if the back will be on screen.
- Light the scene to match the photo. The texture contains the photo's baked-in shading, so opposing light reads as wrong.
- Keep the camera within about ±45° of the original view for photographic quality. Past about 60° the surface is generative.

### Rigging and animation

- The output is a dense triangle mesh, about 1–3 M faces with irregular topology. It is not an animation-ready quad mesh.
- Use it as a **sculpt and retopology base**:
  1. Run high-fidelity with `reliefStrength: 0.5`.
  2. Retopologise (for example Blender QuadriFlow, Instant Meshes, ZRemesher).
  3. Re-bake the 4096 texture onto the new UVs.
- The `_provenance` vertex attribute in the GLB shows which regions were seen in the photo and which were generated. Use it to decide where to trust the shape.

### 3D printing

- Use `--objective fabrication`. It makes the mesh watertight, fills holes and writes STL and 3MF with a printability report.
- Scale is estimated (`metricCalibrated: false`). Set the size in your slicer.
- Fine relief from the photo prints well on the front. The back is smooth by design (unseen smoothing).

### AR, web and real-time

- Use balanced, then decimate to the polygon budget in your engine. The 2048 texture is equivalent on screen.
- The web studio shows the GLB texture directly. The mobile viewer falls back to vertex colours, because React Native cannot decode embedded images.

## What not to expect from one photo

- The back of any subject is TripoSR's guess. On the cat, its colour field shows a faint mirrored face on the back. Whole-surface accuracy stays between 0.31 and 0.44 F@1 % whatever post-processing runs.
- Hair, fur and whiskers are depth discontinuities. They are smoothed out, not modelled strand by strand.
- For full-surface accuracy, use video or multi-view mode: walk around the subject. That pipeline measures every side.
