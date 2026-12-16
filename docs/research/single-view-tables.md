# Single-view study: generated tables

Written by `scripts/single_view_report.py` from `runs/study/single-view/*/results.json`.

## Ground-truth geometry (resolution 256)

| Object | Variant | Faces | Time s | F@1% | F@2% | Front F@1% | Chamfer % diag | Front normal consistency | Front normal error ° |
|---|---|---|---|---|---|---|---|---|---|
| armadillo | raw | 56,424 | 0.0 | 0.287 | 0.483 | 0.416 | 3.33 | 0.650 | 45.4 |
| armadillo | smooth | 56,424 | 0.2 | 0.286 | 0.484 | 0.416 | 3.33 | 0.655 | 45.0 |
| armadillo | relief-s0 | 56,424 | 1.0 | 0.292 | 0.486 | 0.422 | 3.32 | 0.663 | 44.4 |
| armadillo | relief-s1 | 225,696 | 1.4 | 0.291 | 0.485 | 0.420 | 3.32 | 0.665 | 44.2 |
| armadillo | relief-s1-vitl | 225,696 | 1.4 | 0.283 | 0.479 | 0.417 | 3.36 | 0.665 | 44.3 |
| armadillo | relief-s2-vitl | 902,784 | 4.7 | 0.288 | 0.484 | 0.424 | 3.33 | 0.664 | 44.3 |
| armadillo | full | 902,784 | 5.7 | 0.295 | 0.489 | 0.429 | 3.32 | 0.666 | 44.2 |
| armadillo | band-0.01 | 225,696 | 1.4 | 0.293 | 0.487 | 0.419 | 3.31 | 0.662 | 44.5 |
| armadillo | band-0.04 | 225,696 | 1.7 | 0.307 | 0.493 | 0.443 | 3.29 | 0.671 | 43.7 |
| armadillo | band-0.08 | 225,696 | 2.7 | 0.310 | 0.495 | 0.446 | 3.27 | 0.672 | 43.6 |
| armadillo | band-0.25 | 225,696 | 10.4 | 0.320 | 0.507 | 0.454 | 3.25 | 0.667 | 44.0 |
| armadillo | strength-0.5 | 225,696 | 1.4 | 0.291 | 0.487 | 0.421 | 3.32 | 0.663 | 44.3 |
| armadillo | strength-1.5 | 225,696 | 1.3 | 0.297 | 0.489 | 0.426 | 3.31 | 0.666 | 44.2 |
| armadillo | no-smooth | 225,696 | 1.3 | 0.294 | 0.487 | 0.427 | 3.32 | 0.664 | 44.3 |
| armadillo | unseen-smooth-10 | 225,696 | 1.6 | 0.287 | 0.480 | 0.419 | 3.35 | 0.665 | 44.3 |
| armadillo | unseen-smooth-25 | 225,696 | 1.8 | 0.291 | 0.485 | 0.423 | 3.33 | 0.665 | 44.3 |
| bunny | raw | 120,444 | 0.0 | 0.397 | 0.571 | 0.429 | 2.49 | 0.785 | 33.6 |
| bunny | smooth | 120,444 | 0.4 | 0.398 | 0.570 | 0.432 | 2.51 | 0.790 | 33.1 |
| bunny | relief-s0 | 120,444 | 1.4 | 0.394 | 0.570 | 0.418 | 2.48 | 0.807 | 31.6 |
| bunny | relief-s1 | 481,776 | 2.5 | 0.396 | 0.571 | 0.423 | 2.49 | 0.806 | 31.7 |
| bunny | relief-s1-vitl | 481,776 | 2.7 | 0.399 | 0.570 | 0.431 | 2.50 | 0.812 | 31.0 |
| bunny | relief-s2-vitl | 1,927,104 | 8.7 | 0.398 | 0.573 | 0.422 | 2.47 | 0.811 | 31.2 |
| bunny | full | 1,927,104 | 10.5 | 0.399 | 0.571 | 0.433 | 2.49 | 0.811 | 31.1 |
| bunny | band-0.01 | 481,776 | 2.7 | 0.394 | 0.571 | 0.418 | 2.49 | 0.811 | 31.2 |
| bunny | band-0.04 | 481,776 | 3.1 | 0.397 | 0.574 | 0.429 | 2.50 | 0.810 | 31.3 |
| bunny | band-0.08 | 481,776 | 3.7 | 0.393 | 0.576 | 0.433 | 2.54 | 0.807 | 31.3 |
| bunny | band-0.25 | 481,776 | 11.2 | 0.385 | 0.565 | 0.363 | 2.43 | 0.793 | 32.8 |
| bunny | strength-0.5 | 481,776 | 2.6 | 0.396 | 0.570 | 0.423 | 2.50 | 0.806 | 31.7 |
| bunny | strength-1.5 | 481,776 | 2.7 | 0.400 | 0.571 | 0.437 | 2.50 | 0.800 | 32.0 |
| bunny | no-smooth | 481,776 | 2.3 | 0.398 | 0.572 | 0.426 | 2.48 | 0.808 | 31.5 |
| bunny | unseen-smooth-10 | 481,776 | 3.0 | 0.396 | 0.570 | 0.426 | 2.50 | 0.813 | 30.9 |
| bunny | unseen-smooth-25 | 481,776 | 3.4 | 0.396 | 0.569 | 0.425 | 2.50 | 0.812 | 31.1 |
| helmet | raw | 192,968 | 0.0 | 0.373 | 0.595 | 0.516 | 2.36 | 0.813 | 29.4 |
| helmet | smooth | 192,968 | 0.5 | 0.367 | 0.593 | 0.516 | 2.38 | 0.821 | 28.7 |
| helmet | relief-s0 | 192,968 | 1.5 | 0.391 | 0.610 | 0.609 | 2.39 | 0.823 | 27.8 |
| helmet | relief-s1 | 771,872 | 3.3 | 0.378 | 0.599 | 0.541 | 2.35 | 0.820 | 28.2 |
| helmet | relief-s1-vitl | 771,872 | 3.0 | 0.377 | 0.598 | 0.537 | 2.35 | 0.813 | 28.6 |
| helmet | relief-s2-vitl | 3,087,488 | 12.5 | 0.369 | 0.592 | 0.523 | 2.35 | 0.812 | 28.9 |
| helmet | full | 3,087,488 | 13.8 | 0.375 | 0.597 | 0.544 | 2.35 | 0.809 | 29.2 |
| helmet | band-0.01 | 771,872 | 3.0 | 0.374 | 0.595 | 0.529 | 2.36 | 0.821 | 28.0 |
| helmet | band-0.04 | 771,872 | 3.5 | 0.397 | 0.609 | 0.625 | 2.36 | 0.811 | 29.0 |
| helmet | band-0.08 | 771,872 | 3.9 | 0.402 | 0.616 | 0.643 | 2.35 | 0.811 | 29.1 |
| helmet | band-0.25 | 771,872 | 10.5 | 0.412 | 0.621 | 0.678 | 2.35 | 0.821 | 28.5 |
| helmet | strength-0.5 | 771,872 | 3.0 | 0.364 | 0.591 | 0.519 | 2.37 | 0.828 | 27.6 |
| helmet | strength-1.5 | 771,872 | 3.0 | 0.398 | 0.614 | 0.630 | 2.37 | 0.802 | 29.9 |
| helmet | no-smooth | 771,872 | 2.7 | 0.382 | 0.599 | 0.560 | 2.35 | 0.807 | 29.3 |
| helmet | unseen-smooth-10 | 771,872 | 3.8 | 0.371 | 0.594 | 0.522 | 2.35 | 0.816 | 28.3 |
| helmet | unseen-smooth-25 | 771,872 | 4.3 | 0.375 | 0.591 | 0.528 | 2.35 | 0.819 | 28.0 |
| monkey | raw | 124,312 | 0.0 | 0.384 | 0.568 | 0.436 | 2.91 | 0.820 | 30.5 |
| monkey | smooth | 124,312 | 0.4 | 0.384 | 0.555 | 0.434 | 3.15 | 0.817 | 31.0 |
| monkey | relief-s0 | 124,312 | 1.1 | 0.402 | 0.575 | 0.458 | 2.95 | 0.793 | 32.4 |
| monkey | relief-s1 | 497,248 | 2.4 | 0.405 | 0.572 | 0.460 | 3.01 | 0.789 | 33.0 |
| monkey | relief-s1-vitl | 497,248 | 2.4 | 0.396 | 0.565 | 0.449 | 3.11 | 0.789 | 33.1 |
| monkey | relief-s2-vitl | 1,988,992 | 7.7 | 0.394 | 0.564 | 0.446 | 3.13 | 0.783 | 33.6 |
| monkey | full | 1,988,992 | 9.9 | 0.394 | 0.565 | 0.446 | 3.13 | 0.785 | 33.5 |
| monkey | band-0.01 | 497,248 | 2.2 | 0.388 | 0.560 | 0.434 | 3.17 | 0.791 | 33.0 |
| monkey | band-0.04 | 497,248 | 2.5 | 0.404 | 0.581 | 0.467 | 2.92 | 0.796 | 32.5 |
| monkey | band-0.08 | 497,248 | 3.1 | 0.403 | 0.597 | 0.475 | 2.58 | 0.807 | 31.5 |
| monkey | band-0.25 | 497,248 | 9.6 | 0.445 | 0.703 | 0.498 | 2.06 | 0.806 | 31.2 |
| monkey | strength-0.5 | 497,248 | 2.3 | 0.387 | 0.555 | 0.434 | 3.21 | 0.808 | 31.7 |
| monkey | strength-1.5 | 497,248 | 2.2 | 0.410 | 0.586 | 0.471 | 2.89 | 0.774 | 34.2 |
| monkey | no-smooth | 497,248 | 2.1 | 0.396 | 0.565 | 0.449 | 3.12 | 0.786 | 33.4 |
| monkey | unseen-smooth-10 | 497,248 | 2.7 | 0.396 | 0.570 | 0.447 | 3.02 | 0.787 | 33.1 |
| monkey | unseen-smooth-25 | 497,248 | 3.0 | 0.394 | 0.566 | 0.448 | 3.08 | 0.793 | 32.7 |

## TripoSR marching-cubes resolution 256 vs 320 (variant `full`)

| Image | Res. | Extraction s | Peak RSS GB | Faces (full) | Silhouette IoU | F@1% | Front normal consistency |
|---|---|---|---|---|---|---|---|
| armadillo | 256 | 62 | 5.8 | 902,784 | 0.860 | 0.295 | 0.666 |
| armadillo | 320 | 108 | 8.0 | 1,424,768 | 0.860 | 0.291 | 0.668 |
| bunny | 256 | 152 | 15.0 | 1,927,104 | 0.878 | 0.399 | 0.811 |
| bunny | 320 | 320 | 22.3 | 3,048,640 | 0.877 | 0.398 | 0.810 |
| chair | 256 | 96 | 15.5 | 1,339,712 | 0.830 | – | – |
| chair | 320 | 220 | 21.9 | 2,118,016 | 0.829 | – | – |
| hamburger | 256 | 763 | 22.4 | 1,772,864 | 0.600 | – | – |
| hamburger | 320 | 707 | 20.7 | 2,830,080 | 0.597 | – | – |
| helmet | 256 | 742 | 22.3 | 3,087,488 | 0.888 | 0.375 | 0.809 |
| helmet | 320 | 1044 | 20.9 | 4,872,448 | 0.888 | 0.392 | 0.813 |
| monkey | 256 | 343 | 23.0 | 1,988,992 | 0.868 | 0.394 | 0.785 |
| monkey | 320 | 714 | 22.1 | 3,140,992 | 0.867 | 0.397 | 0.783 |
| robot | 256 | 444 | 21.8 | 2,580,480 | 0.844 | – | – |
| robot | 320 | 781 | 21.3 | 4,074,880 | 0.843 | – | – |

## Texture variants (seen surface, from the input camera; 512 px)

| Image | Variant | Front PSNR dB | Front SSIM | Photo texel fraction | Atlas s | Synthesis s |
|---|---|---|---|---|---|---|
| armadillo | vertex | 20.95 | 0.605 | – | – | – |
| armadillo | photo-2048 | 36.98 | 0.885 | 0.438 | 42.2 | – |
| armadillo | photo-4096 | 36.99 | 0.885 | 0.433 | 48.9 | – |
| armadillo | photo-l1-2048 | 38.12 | 0.889 | 0.438 | 42.2 | 146.0 |
| armadillo | photo-adversarial-2048 | 37.85 | 0.888 | 0.438 | 42.2 | 209.1 |
| bunny | vertex | 15.93 | 0.313 | – | – | – |
| bunny | photo-2048 | 33.84 | 0.928 | 0.360 | 62.1 | – |
| bunny | photo-4096 | 33.85 | 0.928 | 0.356 | 66.6 | – |
| bunny | photo-l1-2048 | 33.56 | 0.927 | 0.360 | 62.1 | 159.6 |
| bunny | photo-adversarial-2048 | 33.52 | 0.925 | 0.360 | 62.1 | 211.6 |
| chair | vertex | 18.08 | 0.555 | – | – | – |
| chair | photo-2048 | 33.97 | 0.892 | 0.290 | 36.6 | – |
| chair | photo-4096 | 33.96 | 0.893 | 0.287 | 43.6 | – |
| chair | photo-l1-2048 | 32.81 | 0.889 | 0.290 | 36.6 | 129.6 |
| chair | photo-adversarial-2048 | 32.79 | 0.888 | 0.290 | 36.6 | 215.4 |
| hamburger | vertex | 11.59 | 0.155 | – | – | – |
| hamburger | photo-2048 | 19.73 | 0.779 | 0.163 | 73.8 | – |
| hamburger | photo-4096 | 19.76 | 0.780 | 0.161 | 80.7 | – |
| hamburger | photo-l1-2048 | 19.44 | 0.784 | 0.163 | 73.8 | 129.6 |
| hamburger | photo-adversarial-2048 | 19.28 | 0.774 | 0.163 | 73.8 | 207.9 |
| helmet | vertex | 17.06 | 0.537 | – | – | – |
| helmet | photo-2048 | 30.76 | 0.923 | 0.266 | 129.6 | – |
| helmet | photo-4096 | 30.81 | 0.923 | 0.263 | 136.8 | – |
| helmet | photo-l1-2048 | 30.48 | 0.920 | 0.266 | 129.6 | 128.0 |
| helmet | photo-adversarial-2048 | 30.21 | 0.918 | 0.266 | 129.6 | 205.6 |
| monkey | vertex | 21.26 | 0.556 | – | – | – |
| monkey | photo-2048 | 28.94 | 0.898 | 0.243 | 54.3 | – |
| monkey | photo-4096 | 28.95 | 0.898 | 0.239 | 61.1 | – |
| monkey | photo-l1-2048 | 28.98 | 0.898 | 0.243 | 54.3 | 129.1 |
| monkey | photo-adversarial-2048 | 28.66 | 0.896 | 0.243 | 54.3 | 208.1 |
| robot | vertex | 14.98 | 0.558 | – | – | – |
| robot | photo-2048 | 28.16 | 0.899 | 0.271 | 64.4 | – |
| robot | photo-4096 | 28.22 | 0.901 | 0.268 | 71.8 | – |
| robot | photo-l1-2048 | 28.28 | 0.906 | 0.271 | 64.4 | 130.4 |
| robot | photo-adversarial-2048 | 27.97 | 0.904 | 0.271 | 64.4 | 214.3 |

## Adversarial hold-out test (train on 65% of the seen surface, score the other 35%)

| Image | Method | PSNR dB | SSIM | HF energy ratio | Patch SWD | Train s |
|---|---|---|---|---|---|---|
| armadillo | model | 19.89 | 0.730 | 0.39 | 7.33 | – |
| armadillo | l1 | 22.04 | 0.674 | 0.62 | 5.99 | 140.5 |
| armadillo | adversarial | 20.30 | 0.654 | 0.94 | 6.77 | 228.9 |
| bunny | model | 16.60 | 0.507 | 0.57 | 14.45 | – |
| bunny | l1 | 15.68 | 0.405 | 0.65 | 10.26 | 124.6 |
| bunny | adversarial | 14.57 | 0.330 | 1.27 | 6.33 | 204.4 |
| chair | model | 17.57 | 0.591 | 0.80 | 8.73 | – |
| chair | l1 | 15.83 | 0.523 | 0.87 | 9.24 | 128.2 |
| chair | adversarial | 15.66 | 0.505 | 1.00 | 10.59 | 204.9 |
| hamburger | model | 13.49 | 0.229 | 0.47 | 61.81 | – |
| hamburger | l1 | 13.43 | 0.265 | 0.59 | 45.72 | 131.2 |
| hamburger | adversarial | 12.47 | 0.179 | 1.07 | 26.08 | 206.4 |
| helmet | model | 15.83 | 0.474 | 0.47 | 18.12 | – |
| helmet | l1 | 15.28 | 0.419 | 0.51 | 13.89 | 124.6 |
| helmet | adversarial | 15.13 | 0.400 | 0.59 | 11.30 | 206.1 |
| monkey | model | 19.07 | 0.575 | 0.72 | 19.80 | – |
| monkey | l1 | 19.14 | 0.571 | 0.64 | 16.34 | 128.4 |
| monkey | adversarial | 18.67 | 0.496 | 0.92 | 11.47 | 206.6 |
| robot | model | 14.81 | 0.527 | 0.55 | 23.42 | – |
| robot | l1 | 13.94 | 0.429 | 0.63 | 22.52 | 126.9 |
| robot | adversarial | 13.20 | 0.433 | 0.98 | 14.71 | 204.7 |

## Relief-code iterations on the ground-truth objects

Code versions are described in `docs/research/single-view-study.md`, section 5.

| Object | Code version | Variant | F@1% | Front F@1% | Front normal consistency |
|---|---|---|---|---|---|
| armadillo | study (v1) | raw | 0.287 | 0.416 | 0.650 |
| armadillo | study (v1) | full | 0.295 | 0.429 | 0.666 |
| armadillo | study (v1) | band-0.08 | 0.310 | 0.446 | 0.672 |
| armadillo | study (v1) | band-0.25 | 0.320 | 0.454 | 0.667 |
| armadillo | v3-cubic | full-b08 | 0.315 | 0.453 | 0.674 |
| armadillo | v2-linear | full-b08 | 0.317 | 0.453 | 0.672 |
| armadillo | v4-normals | full-b08 | 0.305 | 0.441 | 0.676 |
| armadillo | v5-detailblur | full-b08 | 0.309 | 0.445 | 0.675 |
| armadillo | v6-native | full-b08 | 0.306 | 0.442 | 0.674 |
| armadillo | final | full-b02 | 0.299 | 0.430 | 0.669 |
| armadillo | final | full-b08 | 0.306 | 0.442 | 0.674 |
| armadillo | final | full-b25 | 0.317 | 0.442 | 0.664 |
| bunny | study (v1) | raw | 0.397 | 0.429 | 0.785 |
| bunny | study (v1) | full | 0.399 | 0.433 | 0.811 |
| bunny | study (v1) | band-0.08 | 0.393 | 0.433 | 0.807 |
| bunny | study (v1) | band-0.25 | 0.385 | 0.363 | 0.793 |
| bunny | v3-cubic | full-b08 | 0.393 | 0.415 | 0.809 |
| bunny | v2-linear | full-b08 | 0.392 | 0.433 | 0.809 |
| bunny | v4-normals | full-b08 | 0.386 | 0.400 | 0.811 |
| bunny | v5-detailblur | full-b08 | 0.386 | 0.402 | 0.812 |
| bunny | v6-native | full-b08 | 0.389 | 0.397 | 0.811 |
| bunny | final | full-b02 | 0.394 | 0.419 | 0.818 |
| bunny | final | full-b08 | 0.389 | 0.397 | 0.811 |
| bunny | final | full-b25 | 0.380 | 0.352 | 0.795 |
| helmet | study (v1) | raw | 0.373 | 0.516 | 0.813 |
| helmet | study (v1) | full | 0.375 | 0.544 | 0.809 |
| helmet | study (v1) | band-0.08 | 0.402 | 0.643 | 0.811 |
| helmet | study (v1) | band-0.25 | 0.412 | 0.678 | 0.821 |
| helmet | v2-target | full-b02 | 0.395 | 0.634 | 0.822 |
| helmet | v2-target | full-b08 | 0.407 | 0.662 | 0.815 |
| helmet | v3-cubic | full-b08 | 0.387 | 0.585 | 0.808 |
| helmet | v2-linear | full-b08 | 0.407 | 0.662 | 0.815 |
| helmet | v4-normals | full-b08 | 0.391 | 0.603 | 0.824 |
| helmet | v5-detailblur | full-b08 | 0.382 | 0.579 | 0.822 |
| helmet | v6-native | full-b08 | 0.406 | 0.659 | 0.828 |
| helmet | final | full-b02 | 0.374 | 0.529 | 0.829 |
| helmet | final | full-b08 | 0.406 | 0.659 | 0.828 |
| helmet | final | full-b25 | 0.393 | 0.638 | 0.829 |
| monkey | study (v1) | raw | 0.384 | 0.436 | 0.820 |
| monkey | study (v1) | full | 0.394 | 0.446 | 0.785 |
| monkey | study (v1) | band-0.08 | 0.403 | 0.475 | 0.807 |
| monkey | study (v1) | band-0.25 | 0.445 | 0.498 | 0.806 |
| monkey | v3-cubic | full-b08 | 0.406 | 0.478 | 0.804 |
| monkey | v2-linear | full-b08 | 0.404 | 0.475 | 0.801 |
| monkey | v4-normals | full-b08 | 0.407 | 0.480 | 0.811 |
| monkey | v5-detailblur | full-b08 | 0.402 | 0.473 | 0.815 |
| monkey | v6-native | full-b08 | 0.400 | 0.476 | 0.820 |
| monkey | final | full-b02 | 0.396 | 0.451 | 0.799 |
| monkey | final | full-b08 | 0.400 | 0.476 | 0.820 |
| monkey | final | full-b25 | 0.443 | 0.486 | 0.814 |
