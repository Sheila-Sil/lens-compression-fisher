# Data Availability

Paragraph for the paper:

> No observational data were used in this work. All lens images, training sets and
> compressed products were simulated and can be regenerated deterministically from
> fixed random seeds. The simulation, compression, Fisher-information and
> detection-floor code is released under the BSD 3-Clause licence at
> https://github.com/Sheila-Sil/lens-compression-fisher (version 1.0.0, archived on
> Zenodo at doi:10.5281/zenodo.XXXXXXX). A single script, `scripts/reproduce.sh`,
> regenerates every table and figure. It takes about 1.5 hours on a four-core CPU,
> and no GPU is required. The trained learned-codec weights and the per-setting
> measurements behind Figures 1–3 and Tables 1–3 are included in the archived
> release. JPEG-2000 compression used OpenJPEG 2.5.4 through Pillow, and the learned
> codec was implemented in JAX.

Before submitting:

* Mint the Zenodo DOI (GitHub → Zenodo integration, then tag `v1.0.0`) and replace
  `XXXXXXX`.
* If the weights and `results/*.json` will not be attached to the Zenodo release,
  delete the sentence about them. They are git-ignored here, so they are not in the
  repository itself.
* The code in this repository is a reimplementation from the paper's Methods (see
  README, "Provenance"). If the paper keeps the numbers from the original code, either
  release that code under this DOI as well, or regenerate the paper's numbers with
  this code so the statement above is literally true.
