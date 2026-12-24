Block-adaptive DCT check: 29 of 30 validation lenses (from 100) with raw SNR >= 2 at b = 0.02″; 512 noise draws per lens

Medians over lenses. Sky error is the pixel MSE in blocks without lens or arc light; 1 means the sky, noise and any faint source in it, was discarded.

| Codec | Setting | Rate (bpp) | R_F | β scatter | Pixel MSE (σ²) | Sky error (σ²) |
|---|---|---|---|---|---|---|
| JPEG-2000 | 0.4 | 0.40 | 0.613 | 0.51 | 0.95 | 0.93 |
| JPEG-2000 | 0.5 | 0.50 | 0.625 | 0.43 | 0.88 | 0.86 |
| JPEG-2000 | 0.75 | 0.74 | 0.651 | 0.27 | 0.72 | 0.71 |
| JPEG-2000 | 1 | 0.99 | 0.691 | 0.13 | 0.60 | 0.61 |
| JPEG-2000 | 1.25 | 1.24 | 0.715 | 0.08 | 0.49 | 0.50 |
| JPEG-2000 | 1.5 | 1.50 | 0.749 | 0.06 | 0.37 | 0.39 |
| Evidence-weighted DCT | 1.7 | 1.35 | 0.882 | 0.03 | 0.58 | 0.57 |
| Evidence-weighted DCT | 2.3 | 0.99 | 0.792 | 0.09 | 0.76 | 0.73 |
| Evidence-weighted DCT | 3 | 0.77 | 0.738 | 0.20 | 0.88 | 0.82 |
| Evidence-weighted DCT | 4.2 | 0.59 | 0.571 | 0.40 | 1.00 | 0.89 |
| Evidence-weighted DCT | 6 | 0.45 | 0.428 | 0.68 | 1.14 | 0.94 |
| Evidence-weighted DCT | 9 | 0.34 | 0.331 | 1.01 | 1.35 | 0.98 |
| Block-adaptive DCT | 1.1 | 1.55 | 0.977 | 0.00 | 0.40 | 0.46 |
| Block-adaptive DCT | 1.6 | 1.03 | 0.955 | 0.02 | 0.68 | 0.77 |
| Block-adaptive DCT | 2.2 | 0.67 | 0.928 | 0.05 | 0.86 | 0.94 |
| Block-adaptive DCT | 3 | 0.50 | 0.879 | 0.10 | 0.95 | 1.00 |
| Block-adaptive DCT | 4.2 | 0.41 | 0.795 | 0.20 | 1.00 | 1.01 |
| Block-adaptive DCT | 6.5 | 0.34 | 0.679 | 0.39 | 1.08 | 1.01 |
| Block-adaptive DCT, retuned for the sky | 2.6 | 1.11 | 0.836 | 0.01 | 0.59 | 0.62 |
| Block-adaptive DCT, retuned for the sky | 3.2 | 0.82 | 0.784 | 0.04 | 0.77 | 0.79 |
| Block-adaptive DCT, retuned for the sky | 4.2 | 0.51 | 0.681 | 0.13 | 0.95 | 0.95 |
| Block-adaptive DCT, retuned for the sky | 5 | 0.38 | 0.609 | 0.24 | 1.04 | 0.99 |
| Block-adaptive DCT, retuned for the sky | 6.2 | 0.30 | 0.507 | 0.40 | 1.12 | 1.01 |
| Block-adaptive DCT, retuned for the sky | 8 | 0.25 | 0.381 | 0.63 | 1.22 | 1.01 |

Interpolated per lens to a common rate, using the lenses whose measured rates bracket it.

| Rate (bpp) | Codec | Lenses | R_F | β scatter | Pixel MSE (σ²) | Sky error (σ²) |
|---|---|---|---|---|---|---|
| 1 | JPEG-2000 | 29 | 0.692 | 0.13 | 0.60 | 0.61 |
| 1 | Evidence-weighted DCT | 29 | 0.803 | 0.09 | 0.75 | 0.72 |
| 1 | Block-adaptive DCT | 29 | 0.953 | 0.02 | 0.70 | 0.78 |
| 1 | Block-adaptive DCT, retuned for the sky | 26 | 0.816 | 0.02 | 0.66 | 0.69 |
| 0.5 | JPEG-2000 | 29 | 0.625 | 0.43 | 0.87 | 0.86 |
| 0.5 | Evidence-weighted DCT | 28 | 0.481 | 0.55 | 1.08 | 0.92 |
| 0.5 | Block-adaptive DCT | 28 | 0.890 | 0.15 | 0.93 | 0.99 |
| 0.5 | Block-adaptive DCT, retuned for the sky | 29 | 0.657 | 0.15 | 0.96 | 0.94 |

Differences in R_F paired by lens, with a 95% bootstrap interval over lenses.

| Rate (bpp) | Comparison | median ΔR_F | lenses better |
|---|---|---|---|
| 1 | Block-adaptive DCT − Evidence-weighted DCT | +0.148 (+0.120 to +0.197) | 29/29 |
| 1 | Block-adaptive DCT − JPEG-2000 | +0.254 (+0.224 to +0.274) | 29/29 |
| 1 | Block-adaptive DCT − Block-adaptive DCT, retuned for the sky | +0.136 (+0.117 to +0.154) | 26/26 |
| 1 | Block-adaptive DCT, retuned for the sky − JPEG-2000 | +0.114 (+0.100 to +0.143) | 24/26 |
| 0.5 | Block-adaptive DCT − Evidence-weighted DCT | +0.388 (+0.371 to +0.418) | 28/28 |
| 0.5 | Block-adaptive DCT − JPEG-2000 | +0.242 (+0.214 to +0.288) | 27/28 |
| 0.5 | Block-adaptive DCT − Block-adaptive DCT, retuned for the sky | +0.207 (+0.179 to +0.222) | 28/28 |
| 0.5 | Block-adaptive DCT, retuned for the sky − JPEG-2000 | +0.046 (+0.011 to +0.082) | 22/29 |

JPEG-2000 rates are real codestream bytes. DCT rates are ideal code lengths and include the block levels.
