Projected-loss pilot: 48 of 50 test lenses with raw SNR >= 2 at b = 0.02″

| Codec | Seed | Rate (bpp, median) | R_F median | β scatter | Pixel MSE (σ²) |
|---|---|---|---|---|---|
| JPEG-2000 0.75 bpp | – | 0.74 | 0.662 | 0.30 | 0.72 |
| JPEG-2000 1 bpp | – | 0.99 | 0.703 | 0.20 | 0.60 |
| JPEG-2000 1.25 bpp | – | 1.24 | 0.718 | 0.12 | 0.48 |
| JPEG-2000 1.5 bpp | – | 1.50 | 0.734 | 0.07 | 0.37 |
| JPEG-2000 2 bpp | – | 1.99 | 0.887 | 0.05 | 0.19 |
| Pilot 2 codec (inverse decoder), λ=1 | 0 | 0.89 | 0.613 | 0.04 | 0.69 |
| Pilot 2 codec (inverse decoder), λ=2 | 0 | 1.35 | 0.756 | 0.01 | 0.41 |
| Evidence-weighted DCT, scale 2.2 (no training) | – | 1.04 | 0.825 | 0.08 | 0.73 |
| Evidence-weighted DCT, scale 3 (no training) | – | 0.78 | 0.745 | 0.16 | 0.87 |
| Plain DCT, q=3σ (no training) | – | 1.11 | 0.573 | 0.07 | 0.66 |
| Plain DCT, q=3.6σ (no training) | – | 0.85 | 0.489 | 0.17 | 0.84 |
| full, λ=0.063 | 0 | 0.87 | 0.742 | 0.06 | 0.73 |
| full, λ=0.063 | 1 | 0.86 | 0.749 | 0.05 | 0.73 |
| full, λ=0.063 | 2 | 0.89 | 0.748 | 0.05 | 0.72 |
| full, λ=0.084 | 0 | 1.15 | 0.798 | 0.02 | 0.58 |
| full, λ=0.084 | 1 | 1.15 | 0.796 | 0.02 | 0.58 |
| full, λ=0.084 | 2 | 1.16 | 0.800 | 0.02 | 0.57 |
| mu, λ=0.063 | 0 | 0.87 | 0.736 | 0.05 | 0.73 |
| mu, λ=0.063 | 1 | 0.86 | 0.733 | 0.06 | 0.73 |
| mu, λ=0.063 | 2 | 0.88 | 0.738 | 0.06 | 0.73 |
| mu, λ=0.084 | 0 | 1.15 | 0.789 | 0.01 | 0.58 |
| mu, λ=0.084 | 1 | 1.13 | 0.794 | 0.02 | 0.58 |
| mu, λ=0.084 | 2 | 1.15 | 0.793 | 0.02 | 0.57 |
| nu, λ=0.2 | 0 | 0.79 | 0.757 | 0.11 | 0.80 |
| nu, λ=0.2 | 1 | 0.79 | 0.747 | 0.10 | 0.81 |
| nu, λ=0.2 | 2 | 0.79 | 0.748 | 0.10 | 0.80 |
| nu, λ=0.36 | 0 | 1.10 | 0.822 | 0.04 | 0.63 |
| nu, λ=0.36 | 1 | 1.09 | 0.828 | 0.04 | 0.63 |
| nu, λ=0.36 | 2 | 1.09 | 0.810 | 0.04 | 0.64 |
| pixel, λ=0.5 | 0 | 0.79 | 0.461 | 0.10 | 0.81 |
| pixel, λ=0.5 | 1 | 0.79 | 0.463 | 0.08 | 0.81 |
| pixel, λ=0.5 | 2 | 0.80 | 0.465 | 0.14 | 0.81 |
| pixel, λ=0.9 | 0 | 1.19 | 0.612 | 0.03 | 0.54 |
| pixel, λ=0.9 | 1 | 1.19 | 0.606 | 0.01 | 0.54 |
| pixel, λ=0.9 | 2 | 1.19 | 0.609 | 0.01 | 0.54 |

At 1 bpp (interpolated per lens, averaged over seeds). Differences are paired by lens; 95% bootstrap over lenses.

| Codec | R_F median | per-seed medians | median ΔR_F vs JPEG-2000 | lenses better | median ΔR_F vs Pilot 2 codec |
|---|---|---|---|---|---|
| JPEG-2000 | 0.704 | – | – | – | +0.056 (+0.035 to +0.069) |
| Pilot 2 codec | 0.643 | – | -0.056 (-0.069 to -0.035) | 10/48 | – |
| Plain DCT (no training) | 0.537 | – | -0.162 (-0.179 to -0.134) | 1/48 | -0.108 (-0.128 to -0.096) |
| Evidence-weighted DCT (no training) | 0.810 | – | +0.121 (+0.090 to +0.155) | 43/48 | +0.156 (+0.139 to +0.183) |
| full | 0.770 | 0.768, 0.767, 0.767 | +0.071 (+0.062 to +0.088) | 45/48 | +0.130 (+0.109 to +0.137) |
| mu | 0.763 | 0.757, 0.762, 0.761 | +0.060 (+0.046 to +0.087) | 42/48 | +0.119 (+0.104 to +0.133) |
| nu | 0.794 | 0.801, 0.801, 0.790 | +0.102 (+0.086 to +0.139) | 46/48 | +0.160 (+0.143 to +0.171) |
| pixel | 0.543 | 0.544, 0.532, 0.540 | -0.163 (-0.176 to -0.139) | 0/48 | -0.103 (-0.116 to -0.096) |

Other paired differences at the same rate:

| Comparison | median ΔR_F | lenses better |
|---|---|---|
| nu − pixel | +0.252 (+0.240 to +0.267) | 48/48 |
| mu − full | -0.006 (-0.011 to -0.001) | 17/48 |
| nu − full | +0.033 (+0.024 to +0.041) | 41/48 |
| nu − Evidence-weighted DCT | -0.005 (-0.016 to +0.009) | 22/48 |

β scatter and pixel MSE at 1 bpp (interpolated in rate between the two settings; seeds averaged):

| Codec | β scatter | Pixel MSE (σ²) |
|---|---|---|
| JPEG-2000 | 0.20 | 0.60 |
| Pilot 2 codec | 0.03 | 0.62 |
| Plain DCT | 0.11 | 0.74 |
| Evidence-weighted DCT | 0.09 | 0.76 |
| full | 0.04 | 0.66 |
| mu | 0.04 | 0.66 |
| nu | 0.06 | 0.69 |
| pixel | 0.06 | 0.67 |
