# Single-view faces: unseen texture, hair and separable parts

This note covers what changed after feedback on a high-fidelity portrait. The portrait was a suit, tie and glasses, run on a local server. The feedback named four problems:

- The unseen texture "transforms poorly".
- The fine detail looks wrong because the method is too sensitive.
- The hair is not realistic.
- Eyes, hair and the other parts should be separate objects in modelling software and slicers.

The geometry pipeline is unchanged. All of this is texture, labelling and export.

## What was wrong, measured on that run

Seven-view renders of the baked atlas (front, $\pm 45^\circ$, $\pm 90^\circ$, $\pm 135^\circ$, back) and close-ups of the head showed five faults.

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

Before the position rule, the red-lit photo's hair agreement was 0.4 %. These figures predate round two's beard rule (below).

### Eyeglasses without the parsing model

Detection checks the lower rim. Brows and lashes sit above or on the eye, so a thin dark structure under the whole eye means a frame.

- **Score.** Along 36 rays at angles $\theta \in [30^\circ, 150^\circ]$ below each eye, and radii $r \in [0.6\ell, 1.3\ell]$ for eye width $\ell$, take the strongest black-hat response relative to the face's median luminance. The score is the median over the rays:

  $$
  \text{score} = \operatorname*{median}_{\theta}\ \max_{r}\ \frac{\mathrm{BH}(L)\bigl(\mathbf{e} + r\,\mathbf{u}(\theta)\bigr)}{\bar{L}_{\text{face}}}
  $$


| Photos | Score per eye | Detected |
|---|---|---|
| Three with frames | 0.53–1.50 | yes |
| Rendered head, no frame | 0.06 | no |
| Photo with its frame painted out | 0.39 | no |

- **Threshold: $0.45$.** It is close to the painted-out photo (0.39), which leaves a faint trace, so this margin is the weakest number here. More negatives would tighten it.
- **Frame pixels.** Round two (below) replaced the first black-hat/Otsu split with rims traced as closed contours.

### Seams and specks (`yor/reconstruction/texture.py`)

- **Per-texel visibility.** A ray-cast depth map from the photo camera decides visibility for each texel. With $\delta = (\lVert X - C \rVert - D_{\text{first}})/\lVert X - C \rVert$ the relative distance behind the first surface the ray meets, the visibility is $v = 1 - s(\delta;\ 0.003, 0.01)$, where $s$ is smoothstep. This replaces the per-vertex label.
- **Smooth facing weight.** It uses vertex normals averaged over two rings and interpolated per texel, instead of flat face normals.
- **Specks.** Triangles thinner than a texel claim the free texels under their corners and centroid.

### Hair and the back of the head

- **Back of the head.** Its back part, from the lowest hair the photo saw (about ear level) upward, is labelled hair.
- **Hair floor.** No hair is allowed below the lowest hair the photo saw. Long hair lowers that floor itself.
- **Colour sources.** Fill colours come only from pixels well inside each class (eroded by $0.006\,\max(H, W)$ pixels). Pixels at the hairline mix skin and grey the hair.

### Fine detail where the photo did not see (generative, labelled)

Each class (hair, skin, clothing) gets the photo's own high frequencies,

$$
I_{\text{detail}} = I - G_{\sigma} \ast I, \qquad \sigma = 0.004\,\max(H, W),
$$

where $G_\sigma$ is a Gaussian. Round two makes $\sigma$ a searched knob.

- **Patch choice.**
  - The patch is an even square window inside the class, measured by the spread of local detail energy.
  - Its mean colour must be typical of the class.
  - Without the colour test, the clothing patch was the tie: detail RMS $53.9$ against $3.9$ for the suit, so tie stripes would have spread over the jacket.
- **Synthesis.** The patch becomes a random-phase texture (Galerne, Gousseau and Morel 2011): the same amplitude spectrum with one random phase $\varphi$, shared by every channel $c$, added to it:

  $$
  T_c = \mathcal{F}^{-1}\!\Bigl( \mathcal{F}\bigl[(P_c - \bar{P}_c)\, h\bigr] \cdot e^{\,i\varphi} \Bigr), \qquad \varphi = \arg \mathcal{F}[\eta], \quad \eta \sim \mathcal{N}(0, 1),
  $$

  where $h$ is a 2D Hann window. $T$ is then rescaled to the patch's RMS.
  - This keeps grain size, strand direction and colour correlation.
  - It copies no structure, so there is no repeated mouth or eye.
  - It is periodic, so it tiles with no seam.
  - Mirrored tiling, tried first, showed bands and mirror lines.
- **Placement.** Texels address the tile by their position on a cylinder around the class's vertical axis, scaled to the photo's pixel density there: $u = \rho\, r\, \operatorname{atan2}(x_{\perp}, z_{\perp})$ and $v = -\rho\, y$, with $\rho = f / \operatorname{median}\lVert X - C \rVert$ pixels per unit. Strands therefore stay vertical and the weave keeps its size. The cylinder's seam faces the camera, where the photo covers it.

### Hair shading (normal map)

The GLB material gets a tangent-space normal map built from the texture's fine luminance. It was first applied to hair and clothing; round two keeps it for hair only.

- It changes shading, not geometry. A strand pattern cannot become bumps, as photo relief did on the patterned tie.
- It is labelled as a shading cue, not measured relief.

### Separable parts

`object_parts.glb` (textured), `object_parts.obj` (with material) and `object_parts.3mf` (for slicers) hold one named object per part: skin, hair, clothing, eyes, eyebrows, lips and glasses.

- **Unseen surface** takes the class the fill reached.
- **Surface the photo saw squarely** takes the photo's finer class.
- **The glasses** are the frame built from the photo (round two, below), or the prior's frame vertices when the head was generated with its glasses.

The whole-mesh exports are unchanged, so the web viewer and every other mode are unaffected.

## What this does not do

- **Hair strands as geometry.** One photo does not contain the 3D shape of individual strands, so the hair is a surface with strand texture and strand shading. Strand-level geometry needs many views. The multi-image and video modes reconstruct what the cameras saw, including hair outlines, but they do not grow strands either.
- **Lenses.** The rebuilt frame has no lens geometry; the textures have no transparency to give one.
- **A Siamese network** compares two inputs for similarity. It would help matching patches across views in multi-image capture. It is not what limits a single photo, and on faces it must not drift into identity matching, which this project does not do.

## Round two: glasses rebuilt from the photo, and a critic that fights the bake

Feedback on the first round: the glasses are far too big, the face looks wonky, new spots appeared on the suit, a shadow sits under the hair, and the result does not look like a normal person. The request was an adversarial check that compares the model with the photo against a threshold, and keeps improving until it passes.

### Why the glasses were too big

The rule-based frame mask found only part of the frame. On the suit portrait it caught one upper rim, part of one side, and an eyelid crease, and missed the lower rims and the visible temple. Two things followed from that partial mask:

- **The generator built the frame.** TripoSG modelled the glasses as a thick shell fused to the face. The critic measured that shell, seen from the photo's camera, at $2.6\times$ the area of the photo's frame (outline overlap $\mathrm{IoU} = 0.18$).
- **The painted-out photo was half done.** Only the found pixels were removed, so the face texture under the glasses kept rim fragments. This is the "wonky" area around the eyes.

### Rims traced as closed contours (`rimContours`, `frameFromRims`)

- **Tracing.** Rays leave each eye centre at $N = 120$ angles, out to $1.8\ell$. Each ray samples a thin-dark-line response $S_{k,m}$ (a black-hat weighted by darkness). Dynamic programming picks one radius bin $m(k)$ per ray:

  $$
  \max_{m(\cdot)} \sum_{k=1}^{N} S_{k,\,m(k)} - \lambda \sum_{k=1}^{N} \bigl\lvert m(k) - m(k-1) \bigr\rvert \quad \text{s.t.} \quad \lvert m(k) - m(k-1) \rvert \le 3, \ \ m(0) \equiv m(N).
  $$

  The exact response and $\lambda$ are in [mathematics.md](../mathematics.md#eyeglasses-rims-and-frame-yorreconstructionsemanticspy-glassespy).
  - Brows and eyelid creases are strong but local. Only a rim forms a continuous loop, so the smoothness term ties the path to the rim.
- **Width.** Each angle's rim width is the run of strong response around the chosen radius, median-filtered and smoothed around the loop. Rims thicker along the top keep that shape.
- **Bridge and temples.** The bridge joins the two inner upper corners. A temple runs from the outer upper corner along the straightest thin line within $20^\circ$ of level, dark or light: an arm in front of black hair is lighter than the hair. It is drawn only where that line exists.
- **Checked on three photos with frames:** the even-light suit portrait, the red-lit portrait and the night portrait. The contour follows both rims in every one, including the translucent lower rims. A synthetic test checks the recovered outline against a drawn ellipse to within $4$ px.

### Head without glasses, frame as its own part (`buildFrameMesh`)

- **Generation.** With a frame found, TripoSG is given the photo with the frame painted out (Telea inpainting over the mask grown by $4\,\max(H, W)/1024$ px). The mask is grown past the rim edge, because lens bevels catch light just inside it and a generator reads those glints as a frame. The head comes back bare.
- **The front.** The frame mask is extruded on a voxel grid of side $0.003\,W$ ($W$ = face width) and meshed with marching cubes as the zero level set of

  $$
  \phi(\mathbf{p}) = \max\!\Bigl( d_{\mathcal{M}}\bigl(\pi(\mathbf{p})\bigr)\tfrac{z}{f},\ \bigl\lvert z - (a x + b y + c) \bigr\rvert - \tfrac{t}{2} \Bigr), \qquad t = 0.03\,W.
  $$

  The plane $z = a x + b y + c$ sits $0.03\,W$ in front of the nose bridge and $0.12\,W$ in front of the outer eye corners: about 4 mm and 17 mm on a 140 mm face. The frame is about 4 mm thick. If any part of the face stands closer than the frame's back, the whole frame moves forward. Seen from the photo's camera, its outline is the photo's frame by construction.
- **The temples.** Tubes run from each outer rim end to the widest point of the head at that height, halfway back (the ear), then bend down behind it. They are pushed clear of the head surface.
- **Provenance.** The front is labelled `MONOCULAR_ESTIMATED`: its outline is observed and its depth estimated. The temples are `EXTRAPOLATED`.
- **Downstream.**
  - The frame is a separate shell. Mesh cleanup keeps it although it is small.
  - The watertight (printing) variant closes the head alone, then adds the frame back as its own shell, so Poisson does not web the frame to the face.
  - In the texture, the frame does not hide the skin behind it: that skin takes the painted-out photo, not a fill.

### Face and hair rules

- **Beard and stubble are skin.** Hair-class pixels below the nose and within the jaw's width become skin. Before this, a stubbled jaw counted as hair, and the fill carried hair colour over the unseen cheek. This was the dark patch on the side of the face.
- **Back-of-head hair starts behind the ears.** It now begins at $55\,\%$ of the head's depth from the face, not $45\,\%$. On the suit portrait's head, the side of the face reaches $36$–$49\,\%$ of the depth.
- **The normal map is for hair only.** On a dark suit the luminance high-pass is mostly sensor noise and compression, and lit as relief it showed as spots.
- **Detail patches are typical, not flattest.** Among the even windows of a class, the patch is the one whose detail strength is the class median. The flattest window made unseen surface flatter than the photo.

### The adversarial critic (`yor/evaluation/critic.py`)

Nothing is known about the unseen side, so there is no reference to score it against. Instead the critic asks whether the invented surface could pass for the photo. It trains a discriminator, fresh on every call, to tell photo patches from patches of the model rendered at new viewpoints. This is a classifier two-sample test (Lopez-Paz and Oquab, 2017).

- **Views and patches.**
  - The renders are at nine azimuths ($\pm 35^\circ$, $\pm 70^\circ$, $\pm 110^\circ$, $\pm 150^\circ$, $180^\circ$), at $10^\circ$ elevation and the photo's own distance and field of view.
  - They are rendered at twice the size and area-averaged down, as the photo is, so the critic cannot learn the aliasing.
  - Only surface the photo did not see is sampled. Patches are $25 \times 25$ px at $768$ px.
  - Each patch belongs to the class (hair, skin or clothing) that the fill gave it.
- **Features.** Eleven per patch: mean and spread of each Lab channel, edge strength and its spread, fine-detail energy, Laplacian response, and structure-tensor coherence (strands and weave are coherent; blotches are not).
- **Discriminator.** Logistic regression with five-fold out-of-fold predictions. Its AUC is reported per class: $\mathrm{AUC} = 0.5$ means the model's patches pass for the photo's.
- **Why the score is not AUC alone.** A linear discriminator on clean statistics wins outright long before a person sees a problem: $\mathrm{AUC} = 1.0$ on the first run. That leaves nothing to optimise. Realism per class $g$ therefore mixes the AUC margin with a feature gap that keeps falling as the model gets closer:

  $$
  \mathrm{gap}_g = \frac{1}{11}\sum_{f} \frac{\lvert \mu^{\mathcal{F}}_{f} - \mu^{\mathcal{R}}_{f} \rvert}{\sigma^{\mathcal{R}}_{f}} + \frac{1}{22}\sum_{f} \left\lvert \log \frac{\sigma^{\mathcal{F}}_{f}}{\sigma^{\mathcal{R}}_{f}} \right\rvert, \qquad \mathrm{realism}_g = \tfrac{1}{2}\bigl(1 - \operatorname{clip}(2\,\mathrm{AUC}_g - 1, 0, 1)\bigr) + \tfrac{1}{2}\, e^{-\mathrm{gap}_g},
  $$

  where $\mathcal{R}$ are photo patches and $\mathcal{F}$ model patches.
- **Input view against the photo.**
  - Lab $\Delta E$ per class.
  - MediaPipe landmarks on the render against the photo, as mean error over the distance between the eyes.
  - With glasses, the outline overlap (IoU) of the model's frame and the photo's frame.
  - MediaPipe must still find a face at $\pm 35^\circ$.
- **Score.**
  - The score is a weighted mean of the components present:

    $$
    \text{score} = \frac{0.4\, \overline{\mathrm{realism}} + 0.2\, e^{-\varepsilon_{\text{lm}}/0.08} + 0.2\, e^{-\widetilde{\Delta E}/10} + 0.1\, \mathrm{IoU}_{\text{frame}} + 0.1\, \rho_{\text{face}}}{\sum \text{weights present}}
    $$

    with $\varepsilon_{\text{lm}}$ the landmark error over the inter-ocular distance, $\widetilde{\Delta E}$ the median input-view colour error, and $\rho_{\text{face}}$ the fraction of $\pm 35^\circ$ views with a face found.
  - The report names, per class, the features furthest from the photo, for example "unseen skin: red-green spread $-2.1\sigma$".
  - A contact sheet rings the patches the discriminator was surest were fake (red) or real (green).
- **Privacy.** Everything runs locally. The discriminator lives for one call and is never stored. No face image leaves the machine, and nothing is compared for identity.

### Generator against critic (`yor/reconstruction/adversarial.py`)

The bake's sensitivity knobs are searched one at a time. The critic retrains after every bake, so each round is judged by a critic fitted against that round.

- **The knobs.**
  - Band of borrowed detail, $\sigma \in \{0.002, 0.004, 0.008\}\,\max(H, W)$; see the results for why it stops there.
  - Detail strength for hair, skin and clothing.
  - How squarely the photo must see a texel.
  - Where back-of-head hair starts.
  - How squarely a vertex must be seen for its class to count.
  - How far inside a class colours are taken.
  - How far class borders blend.
- **Acceptance.** A change is kept only if it beats the best score by more than $0.005$. That is about the critic's own round-to-round noise on an unchanged bake, because it resamples its patches.
- **Stopping.** The search stops at the threshold or the round budget.
- **In the pipeline.** The high-fidelity and research profiles run it on a 1024 px search atlas: threshold $0.7$, 8 rounds, critic at $512$ px. The winning settings then bake the full $4096$ px texture. `metrics/critic.json` keeps every round. The texture's provenance text gives the score and the threshold.
- **Offline.** `scripts/adversarial_bake.py <run> <out>` re-bakes a finished run with the search. `scripts/critique_run.py <run>` only scores it.

### Results on the suit portrait

**First, the run the feedback was about.** That is the TripoSG head with fused glasses, re-baked with the new rules. A ten-round search ($2048$ px atlas) took the score from $0.547$ to $0.559$. Only one change was accepted: a wider detail band, $\sigma = 0.004 \to 0.016\,\max(H, W)$. New-view realism went from $0.135$ to $0.174$, and the hair feature gap from $1.49$ to $0.91$.

**What the critic still flags:**
- Unseen skin has too little colour variation (red-green spread $-1.6\sigma$).
- Unseen suit lacks the weave's directional structure (coherence $-1.1\sigma$).
- The fused frame is $2.1$–$2.6\times$ the photo frame's area.

No bake setting fixes these; they need the rebuilt frame and better synthesis. The discriminator still separates new-view patches from photo patches ($\mathrm{AUC} = 0.94$–$1.0$). An honest reading is that the unseen surface does not yet pass for the photo. The critic now measures how far off it is and where.

**Then the full pipeline with every round-two change** (job `danish1-v4`, high-fidelity profile, CPU only: $1{,}263$ s with TripoSG's latents reused, of which the texture search took $371$ s):

| | Fused-glasses run | `danish1-v4` |
|---|---|---|
| Frame outline overlap with the photo ($\mathrm{IoU}$) | $0.285$ | $0.644$ |
| Frame area against the photo's | $2.1\times$ | $0.94\times$ |
| Landmark error (fraction of inter-ocular distance) | $0.0146$ | $0.0079$ |
| Input-view colour ($e^{-\widetilde{\Delta E}/10}$) | $0.96$ | $0.90$ |
| Faces found at $\pm 35^\circ$ | 2/2 | 2/2 |
| Critic score (threshold $0.7$) | $0.541$ | $0.592$ |

- **The frame.** The rims were found on both eyes with a frame $14$ px thick. TripoSG still drew a faint ghost frame on the painted-out face. Inward-ray thickness found it ($1{,}105$ vertices), and flattening removed it. The frame then needed only a $0.0165$ forward shift to clear the face. The left temple arm was traced in the photo; the right one was too faint, so its tube runs from the rim to the ear with nothing traced behind it.
- **A labelling bug the turntable showed.** On the first bake, the neck, the jaw on one side and the skin below the ear were filled as suit. The "no hair below the lowest hair seen" rule had turned them into clothing by default, and smoothing carried the suit up the neck. Now clothing stops at the highest collar point the photo saw, and anything between the collar and the hairline falls back to skin. A render of the class labels shows a skin neck all the way round, with a level collar line at the back.
- **The generator found the critic's blind spot.** With the neck fixed, the search again chose the widest detail band ($\sigma = 0.016\,\max(H, W)$) and raised the score from $0.574$ to $0.603$. The turntable showed why the number was wrong: random-phase synthesis of so wide a band tiles blotches a few patches across over the hair and neck.
  - The critic's $25$ px patches cannot see structure larger than themselves.
  - A mid-scale band-energy feature, added to catch it, did not: the photo's own hair clumps and face shading carry as much energy at that scale, so the feature scored the blotches as photo-like ($-0.4\sigma$ on skin, $-3.8\sigma$ on hair).
  - The search space now stops at $\sigma = 0.008\,\max(H, W)$, the coarsest band the critic can judge. With that limit the search keeps $0.008$, and the blotches are gone from the turntable.

  This is the classic failure of optimising against a fixed measure: the generator improves the measure, not the thing it stands for. It is the strongest argument in this study for a critic that sees more than one scale, or for keeping a person in the loop before a setting becomes a default.
- **Still flagged.** The discriminator separates new-view patches from photo patches on every class ($\mathrm{AUC} = 0.89$–$1.0$). Unseen skin is too even in colour (red-green spread $-2.2\sigma$) and lacks the photo's directional structure (coherence $-1.6\sigma$). Unseen hair and suit are slightly too uniform (spreads $-0.4$ to $-0.6\sigma$).
