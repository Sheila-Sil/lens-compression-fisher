Transform pilot: lens population

50 random Euclid-like lenses; raw SNR at b = 0.02″: median 5.5 (16–84%: 3.0–9.6); uncompressed 5σ floor: median 5.99e+08 M☉. R_F and β use the 48 lenses with raw SNR ≥ 2 at b = 0.02″; floor shifts use every lens whose floor is on the mass grid.

| Codec | Setting | Rate (bpp, median) | R_F median (16–84%) | β mean | β 16–84% | β range | β error per lens | χ²/dof (β constant) | intrinsic β scatter |
|---|---|---|---|---|---|---|---|---|---|
| JPEG-2000 | 1bpp | 0.99 | 0.703 (0.638–0.734) | +0.01 | -0.10 to +0.19 | -0.55 to +0.49 | 0.03 | 1902/47 | 0.20 |
| JPEG-2000 | 1.5bpp | 1.50 | 0.734 (0.693–0.775) | +0.00 | -0.06 to +0.07 | -0.21 to +0.20 | 0.03 | 366/47 | 0.07 |
| Fixed DCT | q=2.5σ | 1.36 | 0.658 (0.625–0.705) | +0.00 | -0.03 to +0.04 | -0.07 to +0.07 | 0.03 | 55/47 | 0.01 |
| Learned, DCT start | λ=1 | 0.89 | 0.611 (0.573–0.635) | +0.21 | -0.19 to +0.54 | -0.64 to +1.16 | 0.04 | 5164/47 | 0.41 |
| Learned, DCT start | λ=2 | 1.35 | 0.755 (0.718–0.784) | +0.13 | -0.16 to +0.39 | -0.50 to +0.75 | 0.03 | 4841/47 | 0.29 |

| Codec | Setting | Floor shift median (16–84%), dex | Lenses | of which outside measured masses | Detectable subhaloes kept (dn/dM ∝ M^-1.9) |
|---|---|---|---|---|---|
| JPEG-2000 | 1bpp | +0.083 (+0.071 to +0.105) | 50 | 4 | 84% |
| JPEG-2000 | 1.5bpp | +0.071 (+0.061 to +0.092) | 50 | 4 | 86% |
| Fixed DCT | q=2.5σ | +0.098 (+0.083 to +0.111) | 50 | 4 | 82% |
| Learned, DCT start | λ=1 | +0.117 (+0.107 to +0.131) | 50 | 5 | 78% |
| Learned, DCT start | λ=2 | +0.066 (+0.056 to +0.081) | 50 | 5 | 87% |

Floor shifts assume the null bias has been removed. A β that cannot be calibrated away shows up as χ²/dof ≫ 1: the codec's offset differs from lens to lens by more than the statistical error.
