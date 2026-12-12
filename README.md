# lens-compression-fisher

[![DOI](https://zenodo.org/badge/github/1492097386.svg)](https://doi.org/10.5281/zenodo.25113099)

Code for *How Much Dark Matter Signal Does Image Compression Destroy? A rate–distortion
study of strong-lensing substructure under lossy compression for Rubin and Euclid*.

The pipeline simulates galaxy–galaxy lenses with a truncated-isothermal subhalo,
compresses them with three codec families and measures **R_F**: the fraction of
Fisher information on subhalo mass that survives compression after marginalising
over the 15-parameter smooth lens model. It also measures **β**, the spurious
detection signal a codec creates in subhalo-free images. It then converts R_F into
a shift of the 5σ minimum detectable subhalo mass.

> **Provenance.** Every number, table and figure in the paper was produced with this
> code (version 1.0.0, `scripts/reproduce.sh`, seed 0). Details the paper does not
> state are listed under [Implementation details](#implementation-details).

## Quick start

```bash
conda env create -f environment.yml
conda activate lenscomp
QUICK=1 scripts/reproduce.sh    # smoke test in a few minutes, writes to quick/
scripts/reproduce.sh            # full run, ~1.5 h on a 4-core CPU
```

Without conda: `pip install -e ".[learned,test]"`. Pillow must be built with
OpenJPEG; check with `python -c "from PIL import features; print(features.check('jpg_2000'))"`.

## What `reproduce.sh` does

| Step | Command | Output | Time (4 CPU cores) |
|---|---|---|---|
| 1. Render 12,000 training stamps; train the base model (15,000 steps) and fine-tune NC-sub and NC-smooth at λ ∈ {0.5, 2, 8} (3,000 steps each) | `python -m lenscomp train` | `data/training_n12000_seed0.npz`, `data/models/*.npz` | ~65 min |
| 2. Compress 2,048 paired noise realisations at b ∈ {0, 0.01, 0.02, 0.04, 0.08}″ for every codec setting and lens configuration; 300 bootstrap resamples | `python -m lenscomp sweep` | `results/<config>/<codec>.json` | ~15 min |
| 3. Detection floor and tables | `python -m lenscomp analyse` | `tables/*.md` | <1 min |
| 4. Figures | `python -m lenscomp figures` | `figures/*.png` | <1 min |
| 5. Unit tests | `pytest tests` | — | seconds |

Every step can be rerun on its own, and `train` skips any model that already exists.
Every random draw is seeded (`--seed`, default 0), so reruns on the same software
versions give identical results.

## Repository layout

```
lenscomp/
  cosmology.py      flat ΛCDM distances; tSIS mass M = π Σ_cr D_l² b r_t      (§3.1)
  lens.py           instruments, SIE + shear, sources, lens light, renderer     (§3.1)
  detection.py      Jacobian, s⊥ = (I − J(JᵀJ)⁻¹Jᵀ)s, matched filter T          (§3.2)
  codecs/
    base.py         codec interface; 512×512 mosaics of 8×8 cutouts            (§3.3)
    quantize.py     subtractive dithering; closed form R_F = (1 + q²/12σ²)⁻¹    (§3.3, §4.1)
    rice.py         exact fpack-style Rice bit count; zero-order entropy        (§3.3, §5.2)
    jpeg2000.py     OpenJPEG via Pillow, 9/7 wavelet, 5 levels, rate control    (§3.3)
    learned.py      JAX mean–scale hyperprior; training loop; codec wrapper    (§3.3)
  training_data.py  randomised training lenses, with and without subhaloes      (§3.3)
  experiment.py     R_F, β and bootstrap errors for one codec setting           (§3.4)
  analysis.py       M_min, Tables 0–3                                           (§4.5, §5.2)
  figures.py        Figures 1–4
  __main__.py       command-line interface
scripts/reproduce.sh
tests/test_pipeline.py
environment.yml, pyproject.toml
DATA_AVAILABILITY.md
```

## Paper element → code

| Paper | Produced by | File |
|---|---|---|
| Raw-SNR table (§3.1) | `analysis.snr_table` | `tables/table0_snr.md` |
| Table 1: closed form vs measured | `analysis.table1` | `tables/table1_quantize.md` |
| Table 2: 5σ detection floor | `analysis.floor_table`, `table2` | `tables/table2_detection_floor.md` |
| Table 3: sky-noise rates | `analysis.table3` | `tables/table3_sky_noise_rates.md` |
| Figure 1: science rate–distortion | `figures.fig1` | `figures/fig1_rate_distortion.png` |
| Figure 2: pixel MSE vs R_F | `figures.fig2` | `figures/fig2_pixel_vs_science.png` |
| Figure 3: null bias β | `figures.fig3` | `figures/fig3_null_bias.png` |
| Figure 4: example images | `figures.fig4` | `figures/fig4_images.png` |

## Conventions

* Images are in units of the background noise σ, which is white and Gaussian. Fluxes,
  MSE and the statistic T are all in σ units.
* The 15 nuisance parameters are θ_E, e1, e2, lens centre (2), shear (2), source
  amplitude, position (2), size, ellipticity (2), lens-light amplitude and size
  (`lens.NUISANCE`). The Jacobian uses central differences with step 10⁻³.
* `R_F = (mean ΔT / sd T₀)² / (‖s⊥‖ / sd T_raw)²`, with noise draws paired across
  subhalo strengths and codecs. `β = mean(T₀,compressed − T₀,raw) / sd T_raw`.
* Rates are total bits over total pixels: the full codestream for JPEG-2000, the exact
  Rice bit count (32-bit row seeds plus 5-bit block headers) for quantization, and
  the ideal code length −log₂p under the learned entropy models for the learned codec.

## Implementation details

These choices are not spelled out in the paper:

1. **Subhalo position.** The code computes the brightest arc pixel
   (`Renderer.brightest_arc_pixel`) instead of hard-coding it: (+1.15″, −0.25″) for
   the Euclid-like configurations and (+1.10″, −0.10″) for the Rubin-like one.
2. **SIE normalisation.** The code uses Keeton's intermediate-axis form, with
   q = (1−|e|)/(1+|e|).
3. **Truncated SIS.** The projected deflection is b inside r_t and b·r_t/r outside,
   which gives exactly M = π Σ_cr D_l² b r_t. Masses match the paper to two figures.
4. **Training-set distributions.** θ_E ∈ U(0.8, 1.6)″, ellipticity and shear
   components ~ N(0, 0.1) and N(0, 0.03), source offset within ±0.25″,
   R_eff ∈ U(0.08, 0.35)″, and subhaloes within ±0.2″ of the Einstein ring
   (`training_data.py`).
5. **Learned-codec details.** Inputs are divided by 20 before the network, the scale
   floor is 0.11, gradients are clipped to norm 1, warm-up is 5 % of the steps and
   cosine decay ends at 1 % of the peak rate. The paper does not give these.
6. **Rice coding** is implemented as an exact bit count, not a bitstream writer.
   This gives the same rates.
7. **Detection floor.** R_F is averaged over the four subhalo strengths and
   interpolated in log rate. Rates within 5 % of the measured range take the end
   value; nothing is extrapolated further than that.

## Headline results

Full run (`scripts/reproduce.sh`, seed 0, OpenJPEG 2.5.4, JAX 0.12.1), as printed in
the paper:

| Quantity | Euclid-like bright | Euclid-like faint | Rubin-like |
|---|---|---|---|
| Raw SNR at b = 0.02″ (7.5 × 10⁸ M☉) | 8.4 | 4.4 | 1.1 |
| Uncompressed 5σ floor M_min (M☉) | 4.4 × 10⁸ | 8.6 × 10⁸ | 3.0 × 10⁹ |
| R_F, JPEG-2000 at 2 bpp | 0.878 ± 0.013 | 0.879 ± 0.014 | 0.893 ± 0.018 |
| R_F, Quantize + Rice at q = 2σ | 0.742 ± 0.017 | 0.762 ± 0.018 | 0.759 ± 0.024 |
| R_F, learned NC-sub at λ = 2 | 0.299 ± 0.011 (1.06 bpp) | 0.441 ± 0.017 (0.99 bpp) | — |
| Null bias β, JPEG-2000 at 0.35 bpp | −1.18 ± 0.03σ | −0.80 ± 0.03σ | −0.43 ± 0.02σ |

The closed form R_F = (1 + q²/12σ²)⁻¹ agrees with all 72 quantization settings
(6 steps × 4 masses × 3 lenses) within three statistical errors, 66 of them within two.

## Tests

```bash
pytest tests
```

The tests check the subhalo masses against the paper, that the mosaics round-trip,
that dithered quantization error is uniform and unbiased, the Rice bit counts, that
s⊥ is orthogonal to the Jacobian, that R_F for quantization matches the closed form,
and that JPEG-2000 hits its target rate.

## Citation and licence

If you use this code, please cite the paper (Sil 2026) and the archived code:
version 1.0.0 is doi:[10.5281/zenodo.25113100](https://doi.org/10.5281/zenodo.25113100).
BSD 3-Clause licence; see `LICENSE`.
