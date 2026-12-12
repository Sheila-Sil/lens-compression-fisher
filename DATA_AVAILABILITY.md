# Data Availability

Paragraph for the paper:

> No observational data were used in this work. All lens images, training sets and
> compressed products were simulated and can be regenerated deterministically from
> fixed random seeds. The simulation, compression, Fisher-information and
> detection-floor code is released under the BSD 3-Clause licence at
> https://github.com/Sheila-Sil/lens-compression-fisher (version 1.0.0, archived on
> Zenodo at doi:10.5281/zenodo.25113100). A single script, `scripts/reproduce.sh`,
> regenerates every table and figure, including the trained learned-codec weights and
> the per-setting measurements behind them. It takes about 1.5 hours on a four-core
> CPU, and no GPU is required. JPEG-2000 compression used OpenJPEG 2.5.4 through Pillow, and the learned
> codec was implemented in JAX.
