Decoder test: trained decoder against S = A⁻¹

50 random Euclid-like lenses; raw SNR at b = 0.02″: median 5.5 (16–84%: 3.0–9.6); uncompressed 5σ floor: median 5.99e+08 M☉. R_F and β use the 48 lenses with raw SNR ≥ 2 at b = 0.02″; floor shifts use every lens whose floor is on the mass grid.

| Codec | Setting | Rate (bpp, median) | R_F median (16–84%) | β mean | β 16–84% | β range | β error per lens | χ²/dof (β constant) | intrinsic β scatter |
|---|---|---|---|---|---|---|---|---|---|
| Learned, DCT start | λ=1, trained decoder | 0.89 | 0.611 (0.573–0.635) | +0.21 | -0.19 to +0.54 | -0.64 to +1.16 | 0.04 | 5164/47 | 0.41 |
| Learned, DCT start | λ=1, inverse decoder | 0.89 | 0.613 (0.577–0.635) | +0.01 | -0.03 to +0.06 | -0.10 to +0.14 | 0.03 | 108/47 | 0.04 |
| Learned, DCT start | λ=2, trained decoder | 1.35 | 0.755 (0.718–0.784) | +0.13 | -0.16 to +0.39 | -0.50 to +0.75 | 0.03 | 4841/47 | 0.29 |
| Learned, DCT start | λ=2, inverse decoder | 1.35 | 0.756 (0.714–0.786) | -0.01 | -0.02 to +0.01 | -0.08 to +0.09 | 0.02 | 61/47 | 0.01 |

| Codec | Setting | Floor shift median (16–84%), dex | Lenses | of which outside measured masses | Detectable subhaloes kept (dn/dM ∝ M^-1.9) |
|---|---|---|---|---|---|
| Learned, DCT start | λ=1, trained decoder | +0.117 (+0.107 to +0.131) | 50 | 5 | 78% |
| Learned, DCT start | λ=1, inverse decoder | +0.116 (+0.105 to +0.131) | 50 | 4 | 78% |
| Learned, DCT start | λ=2, trained decoder | +0.066 (+0.056 to +0.081) | 50 | 5 | 87% |
| Learned, DCT start | λ=2, inverse decoder | +0.065 (+0.056 to +0.081) | 50 | 5 | 87% |

Floor shifts assume the null bias has been removed. A β that cannot be calibrated away shows up as χ²/dof ≫ 1: the codec's offset differs from lens to lens by more than the statistical error.

Null bias predicted from the trained transform alone, ŝ⊥ᵀ(SAμ₀ − μ₀), against the measured β (lenses with raw SNR ≥ 2 at b = 0.02″):

| Setting | Correlation | RMS β | RMS (β − prediction) |
|---|---|---|---|
| λ=1, trained decoder | 0.994 | 0.455 | 0.047 |
| λ=2, trained decoder | 0.995 | 0.314 | 0.030 |
