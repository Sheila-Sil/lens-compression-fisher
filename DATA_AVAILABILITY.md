# Data Availability

Paragraph for the paper:

> No observational data were used in this work. All lens images, training sets and
> compressed products were simulated and can be regenerated deterministically from
> fixed random seeds. The simulation, compression, Fisher-information and
> detection-floor code is released under the BSD 3-Clause licence at
> https://github.com/Sheila-Sil/lens-compression-fisher (version 1.0.0, archived on
> Zenodo at doi:10.5281/zenodo.XXXXXXX). A single script, `scripts/reproduce.sh`,
> regenerates every table and figure. It takes about 3.5 hours on a four-core CPU,
> and no GPU is required. The trained learned-codec weights and the per-setting
> measurements behind Figures 1, 2 and 4 and Tables 1–4 are archived separately at
> doi:10.5281/zenodo.YYYYYYY. JPEG-2000 compression used OpenJPEG 2.5.4 through
> Pillow, and the learned codec was implemented in JAX.

Before submitting:

1. **Merge, then tag.** Merge the pre-submission changes into `main` first, so the
   archived snapshot contains them. Enable the repository in Zenodo (Zenodo → GitHub
   → flip the switch for `lens-compression-fisher`), then create a GitHub *release*
   (not just a tag) named `v1.0.0`. Zenodo archives the release and mints the
   software DOI; replace `XXXXXXX` above and in the paper.
2. **Check the paper's DOI.** The paper currently cites `10.5281/zenodo.25113100`,
   which was written before any release existed. Replace it with the DOI from step 1.
3. **Archive the data products.** Zenodo's GitHub integration archives only the
   source tree, and the weights and `results/*.json` are git-ignored, so they will
   not be in that record. Run `scripts/reproduce.sh` (or keep an existing full run),
   then `scripts/package_release.sh`, and upload `dist/lenscomp-1.0.0-products.tar.gz`
   as a separate Zenodo dataset record (Upload → New upload, link it to the software
   record as "is supplement to"). Replace `YYYYYYY` with its DOI. If you would rather
   not archive the products, delete that sentence: everything regenerates bit for bit
   from seed 0 with the pinned versions in `environment.yml`.
