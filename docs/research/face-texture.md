# Single-view faces: unseen texture, hair and separable parts

This note covers what changed after feedback on a high-fidelity portrait. The portrait was a suit, tie and glasses, run on a local server. The feedback named four problems:

- The unseen texture "transforms poorly".
- The fine detail looks wrong because the method is too sensitive.
- The hair is not realistic.
- Eyes, hair and the other parts should be separate objects in modelling software and slicers.

The geometry pipeline is unchanged. All of this is texture, labelling and export.

## What was wrong, measured on that run

Seven-view renders of the baked atlas (front, ±45°, ±90°, ±135°, back) and close-ups of the head showed five faults.

1. **Face parsing was blocked.** The parsing model is licensed for research use only, so it only runs with `YOR_ALLOW_NONCOMMERCIAL=1`. The local server did not set it, so the job ran without hair, skin and clothing classes. The colour fill then spread face skin over the back and the left side of the head, and the 3D glasses frame took skin and lens-reflection colours.
2. **The photo/fill border was jagged.**
   - The photo's weight came from a per-vertex "seen" label interpolated across each triangle, so its border followed triangle edges as a staircase.
   - The facing weight used flat face normals, so it stepped at every triangle.
3. **Dark specks.** Every speck traced back to a triangle that the UV unwrap flattened to below one texel (22 of 22 sampled speck pixels; UV area 0). Such a triangle covers no texel centre, so nothing painted its texels.
4. **Flat paint.** The fill (harmonic interpolation of photo colours) has no high frequencies, so the back of the head and the suit looked airbrushed.
5. **Black hair and a black suit are the same colour.** Once classes existed, choosing a class by colour let hair run down the back of the suit.

## Changes

### Face classes without the research-only model (`yor/reconstruction/semantics.py`)

MediaPipe landmarks (Apache-2.0, local) place the face. The photo's own skin colour, measured inside the face, separates ears and neck from hair and clothing.

- **Skin model.** A Lab chroma model built from the cheeks and forehead, with the eyes, brows, lips and glasses masked out.
- **Hair is a rule of position, not colour, above the brows.**
  - Under coloured light, hair and skin share a hue (the red-lit portrait).
  - A bald crown labelled "hair" still carries its own skin colours to the back of the head.
- **Neck** is skin-like and must touch the face, so a skin-tinted shirt lower down is not neck.
- **Eyes, brows and lips** come from landmark outlines. They name parts; they lend no colour to the fill.

Agreement with the parsing model, over pixels of the photo foreground (the parser was run only to evaluate):

| Photo | Overall | Skin | Hair | Clothing |
|---|---|---|---|---|
| Suit, tie, glasses (even light) | 97.7 % | 85.9 % | 97.9 % | 99.6 % |
| Red-lit, glasses | 89.1 % | 90.1 % | 83.5 % | 90.2 % |
| Night, purple light, glasses | 88.3 % | 73.1 % | 99.2 % | 95.4 % |

Before the position rule, the red-lit photo's hair agreement was 0.4 %.

### Eyeglasses without the parsing model

Detection checks the lower rim. Brows and lashes sit above or on the eye, so a thin dark structure under the whole eye means a frame.

- **Score.** Along 36 rays below each eye, from 0.6 to 1.3 eye-widths out, take the strongest black-hat response relative to the face's luminance. The score is the median over the rays.

| Photos | Score per eye | Detected |
|---|---|---|
| Three with frames | 0.53–1.50 | yes |
| Rendered head, no frame | 0.06 | no |
| Photo with its frame painted out | 0.39 | no |

- **Threshold: 0.45.** It is close to the painted-out photo (0.39), which leaves a faint trace, so this margin is the weakest number here. More negatives would tighten it.
- **Frame pixels.** They come from the same black-hat/Otsu split the parser path uses, inside a landmark region around the eyes, with the eye openings cut out.

### Seams and specks (`yor/reconstruction/texture.py`)

- **Per-texel visibility.** A ray-cast depth map from the photo camera decides visibility for each texel. The weight is 1 when the texel is the first surface its ray meets, fading to 0 by 1 % behind. This replaces the per-vertex label.
- **Smooth facing weight.** It uses vertex normals averaged over two rings and interpolated per texel, instead of flat face normals.
- **Specks.** Triangles thinner than a texel claim the free texels under their corners and centroid.

### Hair and the back of the head

- **Back of the head.** Its back half, from the lowest hair the photo saw (about ear level) upward, is labelled hair.
- **Hair floor.** No hair is allowed below the lowest hair the photo saw. Long hair lowers that floor itself.
- **Colour sources.** Fill colours come only from pixels well inside each class (eroded by 0.6 % of the image). Pixels at the hairline mix skin and grey the hair.

### Fine detail where the photo did not see (generative, labelled)

Each class (hair, skin, clothing) gets the photo's own high frequencies: the image minus a blur at σ = 0.4 % of the image.

- **Patch choice.**
  - The patch is the most uniform square window inside the class, measured by the spread of local detail energy.
  - Its mean colour must be typical of the class.
  - Without the colour test, the clothing patch was the tie: detail RMS 53.9 against 3.9 for the suit, so tie stripes would have spread over the jacket.
- **Synthesis.** The patch becomes a random-phase texture (Galerne, Gousseau and Morel 2011): the same amplitude spectrum with one random phase added to every channel.
  - This keeps grain size, strand direction and colour correlation.
  - It copies no structure, so there is no repeated mouth or eye.
  - It is periodic, so it tiles with no seam.
  - Mirrored tiling, tried first, showed bands and mirror lines.
- **Placement.** Texels address the tile by their position on a cylinder around the class's vertical axis, scaled to the photo's pixel density there. Strands therefore stay vertical and the weave keeps its size. The cylinder's seam faces the camera, where the photo covers it.

### Hair and fabric shading (normal map)

The GLB material gets a tangent-space normal map built from the texture's fine luminance, for hair and clothing texels only.

- It changes shading, not geometry. A strand or weave pattern cannot become bumps, as photo relief did on the patterned tie.
- It is labelled as a shading cue, not measured relief.

### Separable parts

`object_parts.glb` (textured), `object_parts.obj` (with material) and `object_parts.3mf` (for slicers) hold one named object per part: skin, hair, clothing, eyes, eyebrows, lips and glasses.

- **Unseen surface** takes the class the fill reached.
- **Surface the photo saw squarely** takes the photo's finer class.
- **The glasses** are the prior's frame vertices.

The whole-mesh exports are unchanged, so the web viewer and every other mode are unaffected.

## What this does not do

- **Hair strands as geometry.** One photo does not contain the 3D shape of individual strands, so the hair is a surface with strand texture and strand shading. Strand-level geometry needs many views. The multi-image and video modes reconstruct what the cameras saw, including hair outlines, but they do not grow strands either.
- **The 3D glasses frame is still thicker than the real one.** It comes from the generated shape. Its texture now follows the photo where the two frames overlap, and the frame colour elsewhere.
- **A Siamese network** compares two inputs for similarity. It would help matching patches across views in multi-image capture. It is not what limits a single photo, and on faces it must not drift into identity matching, which this project does not do.
