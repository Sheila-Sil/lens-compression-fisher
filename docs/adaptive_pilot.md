Block-adaptive DCT check: 29 of 30 validation lenses (from 100) with raw SNR >= 2 at b = 0.02″; 512 noise draws per lens

Medians over lenses. Sky error is the pixel MSE in blocks without lens or arc light; 1 means the sky, noise and any faint source in it, was discarded.

| Codec | Setting | Rate (bpp) | R_F | β scatter | Pixel MSE (σ²) | Sky error (σ²) |
|---|---|---|---|---|---|---|
| JPEG-2000 | 0.4 | 0.40 | 0.613 | 0.51 | 0.95 | 0.93 |
| JPEG-2000 | 0.5 | 0.50 | 0.625 | 0.43 | 0.88 | 0.86 |
| JPEG-2000 | 0.75 | 0.74 | 0.651 | 0.27 | 0.72 | 0.71 |
| JPEG-2000 | 1 | 0.99 | 0.691 | 0.13 | 0.60 | 0.61 |
| JPEG-2000 | 1.25 | 1.24 | 0.715 | 0.08 | 0.49 | 0.50 |
| Evidence-weighted DCT | 1.7 | 1.35 | 0.882 | 0.03 | 0.58 | 0.57 |
| Evidence-weighted DCT | 2.3 | 0.99 | 0.792 | 0.09 | 0.76 | 0.73 |
| Evidence-weighted DCT | 3 | 0.77 | 0.738 | 0.20 | 0.88 | 0.82 |
| Evidence-weighted DCT | 4.2 | 0.59 | 0.571 | 0.40 | 1.00 | 0.89 |
| Evidence-weighted DCT | 6 | 0.45 | 0.428 | 0.68 | 1.14 | 0.94 |
| Block-adaptive DCT | 1.1 | 1.55 | 0.977 | 0.00 | 0.40 | 0.46 |
| Block-adaptive DCT | 1.6 | 1.03 | 0.955 | 0.02 | 0.68 | 0.77 |
| Block-adaptive DCT | 2.2 | 0.67 | 0.928 | 0.05 | 0.86 | 0.94 |
| Block-adaptive DCT | 3 | 0.50 | 0.879 | 0.10 | 0.95 | 1.00 |
| Block-adaptive DCT | 4.2 | 0.41 | 0.795 | 0.20 | 1.00 | 1.01 |

Interpolated per lens to a common rate. Differences are paired by lens, with a 95% bootstrap interval over lenses. Lenses whose measured rates do not bracket the target are left out.

| Rate (bpp) | Codec | R_F median | Block-adaptive minus this codec | Lenses where adaptive is better |
|---|---|---|---|---|
| 1 (29 lenses) | JPEG-2000 | 0.692 | +0.254 (+0.224 to +0.274) | 29/29 |
| 1 (29 lenses) | Evidence-weighted DCT | 0.803 | +0.148 (+0.120 to +0.197) | 29/29 |
| 1 (29 lenses) | Block-adaptive DCT | 0.953 | – | – |
| 0.5 (22 lenses) | JPEG-2000 | 0.630 | +0.261 (+0.220 to +0.308) | 22/22 |
| 0.5 (22 lenses) | Evidence-weighted DCT | 0.499 | +0.384 (+0.365 to +0.432) | 22/22 |
| 0.5 (22 lenses) | Block-adaptive DCT | 0.895 | – | – |

JPEG-2000 rates are real codestream bytes. DCT rates are ideal code lengths and include the block levels.
