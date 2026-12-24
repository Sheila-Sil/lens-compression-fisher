# lens-compression-fisher

Code for *How Much Dark Matter Signal Does Image Compression Destroy? A rate–distortion
study of strong-lensing substructure under lossy compression for Rubin and Euclid*.

The pipeline simulates galaxy–galaxy lenses with a truncated-isothermal subhalo,
compresses them with three codec families and measures **R_F**: the fraction of
Fisher information on subhalo mass that survives compression after marginalising
over the 15-parameter smooth lens model. It also measures **β**, the spurious
detection signal a codec creates in subhalo-free images. It then converts R_F into
a shift of the 5σ minimum detectable subhalo mass.

![Retained Fisher information against bit rate](docs/fig1_rate_distortion.jpg)

*Retention of subhalo-mass information against bit rate, Euclid-like bright lens (paper, Figure 1).*

> **Provenance.** Every number, table and figure in the paper was produced with this
> code (version 1.0.0, `scripts/reproduce.sh`, seed 0). Details the paper does not
> state are listed under [Implementation details](#implementation-details).

## Quick start

```bash
conda env create -f environment.yml
conda activate lenscomp
QUICK=1 scripts/reproduce.sh    # smoke test in a few minutes, writes to quick/
scripts/reproduce.sh            # full run, ~3.5 h on a 4-core CPU
```

Without conda: `pip install -e ".[learned,test]"`. Pillow must be built with
OpenJPEG; check with `python -c "from PIL import features; print(features.check('jpg_2000'))"`.

## What `reproduce.sh` does

| Step | Command | Output | Time (4 CPU cores) |
|---|---|---|---|
| 1. Render 12,000 training stamps; train the base model (15,000 steps); fine-tune NC-sub and NC-smooth at λ ∈ {0.5, 2, 8, 32} (3,000 steps each) and NC-signal at the same λ with the signal-preserving loss | `python -m lenscomp train` | `data/training_n12000_seed0.npz`, `data/models/*.npz` | ~2 h |
| 2. Compress 2,048 paired noise realisations at b ∈ {0, 0.01, 0.02, 0.04, 0.08}″ for every codec setting and lens configuration; 300 bootstrap resamples | `python -m lenscomp sweep` | `results/<config>/<codec>.json` | ~20 min |
| 3. Repeat the Quantize + Rice sweep with 8 independent noise and dither seeds (Table 1 check) | `python -m lenscomp check-quantize` | `results/quantize_seeds/` | ~25 min |
| 4. Detection floor, tables and checks | `python -m lenscomp analyse` | `tables/*.md` | ~1 min |
| 5. Lens population: 50 random lenses and subhalo positions, 8 codec settings | `python -m lenscomp population` | `results_population/lens*.json` | ~25 min |
| 6. Population summary (Table 4) | `python -m lenscomp population-summary` | `tables/table4_population.md` | seconds |
| 7. Figures 1–5 | `python -m lenscomp figures` | `figures/*.png` | <1 min |
| 8. Unit tests | `pytest tests` | — | ~1 min |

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
    dct.py          fixed 8×8 DCT baseline (pilot)
    linear.py       learned linear transform started at the DCT (pilot)
    adaptive.py     evidence-weighted DCT with steps chosen per block (pilot)
  training_data.py  randomised training lenses, with and without subhaloes      (§3.3)
  experiment.py     R_F, β and bootstrap errors for one codec setting           (§3.4)
  analysis.py       mass-resolved M_min, Tables 0–3 and their checks            (§4.5, §5.2)
  population.py     random lenses and subhalo positions; Table 4
  figures.py        Figures 1–5
  __main__.py       command-line interface
scripts/reproduce.sh
scripts/package_release.sh   bundle weights, results, tables and figures for Zenodo
tests/test_pipeline.py
environment.yml, pyproject.toml
DATA_AVAILABILITY.md
```

## Paper element → code

| Paper | Produced by | File |
|---|---|---|
| Raw-SNR table (§3.1) | `analysis.snr_table` | `tables/table0_snr.md` |
| Table 1: closed form vs measured | `analysis.table1` | `tables/table1_quantize.md` |
| Table 1 check: pulls, independent seeds | `analysis.table1_check` | `tables/table1_check_systematic.md` |
| Table 2: 5σ detection floor (mass-resolved R_F) | `analysis.floor_table`, `table2` | `tables/table2_detection_floor.md` |
| Table 2 check: mass-averaged shortcut vs R_F(M) | `analysis.shortcut_check` | `tables/table2_check_shortcut.md` |
| Mass dependence of R_F, every setting | `analysis.mass_dependence_table` | `tables/table_mass_dependence.md` |
| Learned codecs at equal rate (NC-sub, NC-smooth, NC-signal) | `analysis.equal_rate_table` | `tables/table_learned_equal_rate.md` |
| Learned-codec R_F per lens and mass (abstract numbers) | `analysis.learned_summary` | `tables/summary_learned.md` |
| Table 4: lens population | `population.population_tables` | `tables/table4_population.md` |
| Table 3: sky-noise rates | `analysis.table3` | `tables/table3_sky_noise_rates.md` |
| Figure 1: science rate–distortion | `figures.fig1` | `figures/fig1_rate_distortion.png` |
| Figure 2: pixel MSE vs R_F | `figures.fig2` | `figures/fig2_pixel_vs_science.png` |
| Figure 3: example images | `figures.fig3` | `figures/fig3_images.png` |
| Figure 4: null bias β | `figures.fig4` | `figures/fig4_null_bias.png` |
| Figure 5: null bias over the lens population | `figures.fig5` | `figures/fig5_population_bias.png` |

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
7. **Detection floor.** For each codec setting, R_F at each of the four subhalo
   strengths is interpolated in log rate (rates within 5 % of the measured range take
   the end value; nothing is extrapolated further). R_F(M) is then interpolated
   linearly in (log M, log R_F) between the measured masses and held at the end
   values outside them, and sqrt(R_F(M)) · SNR_raw(M) = 5 is solved on a fine mass
   grid. Version 1.0.0 of the paper draft used one mass-averaged R_F; the two agree
   within 0.02 dex at 0.35–3 bpp but differ by up to 0.11 dex at 0.1–0.2 bpp
   (`tables/table2_check_shortcut.md`).
8. **NC-signal loss.** Each training macro model is rendered with and without
   subhaloes on the same noise, so x_sub − x_smooth is the noise-free subhalo signal
   s. NC-signal is fine-tuned from the same base model, on the same images, steps
   and schedule as NC-sub, with distortion MSE + μ·mean(((D(x_sub) − D(x_smooth)) − s)²).
   μ = 7 was fixed before any test-lens evaluation, as the ratio of pixel MSE to
   signal distortion of the base model on training crops (6.6).
9. **Lens population.** Macro model, source, lens light and clumps are drawn from the
   training-set priors, with arc peak U(15, 60)σ and lens peak U(15, 120)σ; the
   subhalo goes on a random arc pixel brighter than 30 % of the arc peak (not the
   brightest pixel). Euclid-like instrument, 512 noise realisations and 100
   bootstrap resamples per lens, b ∈ {0.01, 0.02, 0.04}″. R_F and β statistics use
   lenses with raw SNR ≥ 2 at b = 0.02″.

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
| R_F, learned NC-signal at λ = 2 | 0.474 ± 0.015 (1.58 bpp) | 0.631 ± 0.018 (1.46 bpp) | — |
| R_F at 1.5 bpp (interpolated): NC-sub / NC-signal | 0.385 / 0.449 | 0.597 / 0.642 | — |

The MSE-trained codecs saturate: λ = 8 → 32 moves NC-sub from 1.47 to 1.64 bpp and
R_F(0.02″) from 0.382 to 0.396 on the bright lens. NC-signal reaches 0.588 at
2.32 bpp (and 0.65 at 2.7 bpp in a μ = 50 sensitivity run not in the pipeline). At
equal rate it gains 0.04–0.06 at 1.5 bpp and nothing at ≤ 1.25 bpp, and stays well
below JPEG-2000 everywhere (`tables/table_learned_equal_rate.md`).

**Lens population** (50 random Euclid-like lenses, `tables/table4_population.md`):
dithered quantization follows the closed form for every lens (median R_F 0.925 at
q = σ, predicted 0.923; β consistent with zero, χ²/dof ≈ 1). The JPEG-2000 and
learned-codec null bias varies from lens to lens far beyond its errors (χ²/dof
40–170 at ≤ 1 bpp; intrinsic scatter 0.68σ at 0.35 bpp, 0.20σ at 1 bpp) but has
both signs, with population mean consistent with zero (+0.12σ at 0.35 bpp) for
random subhalo positions. Summed over lenses, the fraction of detectable subhaloes
kept (dn/dM ∝ M⁻¹·⁹) is 96 % for q = σ, 86 % for q = 2σ, 94 % for JPEG-2000 at
2 bpp, 79 % at 0.5 bpp, 57 % for NC-sub at λ = 2 and 74 % for NC-signal at λ = 2.

The closed form R_F = (1 + q²/12σ²)⁻¹ agrees with all 72 quantization settings
(6 steps × 4 masses × 3 lenses) within three statistical errors, 66 of them within two.
Within one sweep these 72 points share noise draws and so are strongly correlated;
over 8 independent seeds (576 points) the mean pull is −0.02 and the weighted
fractional offset +0.00 ± 0.02 %, so there is no systematic
(`tables/table1_check_systematic.md`).

## Transform pilot (after the paper)

The paper's learned codecs stop near R_F = 0.40. `python -m lenscomp pilot` tests
whether that is a limit of learned compression or a transform that training failed to
find. It adds two codecs with the same 64 latents per 8×8 block:

* **Fixed DCT** (`codecs/dct.py`): orthonormal 8×8 DCT, uniform rounding, one entropy
  table per frequency fitted on training stamps. No training objective.
* **Learned, DCT start** (`codecs/linear.py`): a linear transform that starts at the DCT
  and is trained with the paper's hyperprior on R + λ·MSE for 4,000 steps per λ.

![Pilot: retention and null-bias scatter](docs/pilot_figure.png)

On the bright lens the DCT-start codec reaches R_F = 0.702 at 1.39 bpp and 0.901 at
2.33 bpp, so the ceiling is not inherent to learned compression; the transform is the main change. Over 50 lenses its median R_F is 0.755
at 1.35 bpp, against 0.734 for JPEG-2000 at 1.5 bpp. Its null bias still varies from lens to
lens by 0.29σ (JPEG-2000: 0.20σ at 1 bpp, 0.07σ at 1.5 bpp; fixed DCT: 0.01σ). Full
tables: [`docs/pilot_sweep.md`](docs/pilot_sweep.md) and
[`docs/pilot_population.md`](docs/pilot_population.md). These results use one training seed.

The pilot takes roughly 25 minutes on two CPU cores. `scripts/pilot_figure.py` draws the
figure and `scripts/time_paired_step.py` times the paper's network on paired 64×64 stamps.

### Decoder test

`python -m lenscomp decoder-test` asks where the DCT-start codec's null bias comes from.
Training on pixel error makes the decoder scale down high spatial frequencies (to about
0.62 of their value at λ = 1 and 0.70 at λ = 2) and leave low ones alone. Shrinking every
frequency equally would be a change of brightness, which the lens model absorbs; unequal
shrinkage is not absorbed and looks like a subhalo.

The test replaces the trained decoder S with the exact inverse of the encoder, S = A⁻¹,
with no retraining and the same bits. Over the lens population the scatter of β falls from
0.41σ to 0.04σ at λ = 1 and from 0.29σ to 0.01σ at λ = 2, while the median R_F stays the
same (0.611 → 0.613 and 0.755 → 0.756). The bias predicted from the trained transform alone
has a correlation of 0.99 with the measured β at both λ. Full tables:
[`docs/decoder_test.md`](docs/decoder_test.md). This uses one training seed and applies to
the linear codec; a nonlinear decoder generally has no exact inverse to swap in.

The command uses the weights in `pilot/models/` and trains them first if they are missing.

### Projected-loss pilot

Where should the bits go near 1 bpp? About 91 % of the marginalised subhalo signal sits in 16 of
the 64 DCT frequencies, while training on pixel error spreads bits evenly over the noise.
`codecs/projected.py` trains the linear codec, with its decoder tied to A⁻¹, on
R + λ·(MSE + weight·science term). `codecs/dct.py:evidence_steps` sets the steps of a fixed DCT
from the same templates with no training. Weights were chosen on 20 validation lenses
(indices 100–119) and scored on the 50-lens population with three seeds.

At 1 bpp the median R_F is 0.794 with the ν term, 0.763 with the projected μ term, 0.770 with
the unprojected signal term, 0.810 for the untrained evidence-weighted DCT and 0.704 for
JPEG-2000. So the gain comes from weighting frequencies by the evidence: training adds nothing
over the closed-form steps in a linear codec, and the projection does not help. The cost is pixel
error (0.69σ² for ν, 0.76σ² for the weighted DCT, 0.60σ² for JPEG-2000). Full tables:
[`docs/projected_pilot.md`](docs/projected_pilot.md), from `scripts/projected_tables.py`.
`scripts/codec_picture.py` draws one lens after each codec.

### Pilot 4: block-adaptive DCT

Does moving bits onto the arcs help before any network is trained? `codecs/adaptive.py` sorts each
8×8 block of the noisy image into one of five activity levels and gives each level its own
evidence-weighted steps. The levels are sent as side information and counted in the rate.

Medians over 29 validation lenses (indices 100–129; the 50 test lenses are not used), each row
using the lenses whose measured rates bracket the target (at least 26):

| Codec | R_F, 1 bpp | R_F, 0.5 bpp | Sky error, 0.5 bpp |
|---|---|---|---|
| JPEG-2000 | 0.692 | 0.625 | 0.86σ² |
| Evidence-weighted DCT | 0.803 | 0.481 | 0.92σ² |
| Block-adaptive DCT | 0.953 | 0.890 | 0.99σ² |
| Block-adaptive DCT, retuned for the sky | 0.816 | 0.657 | 0.94σ² |

Sky error is the pixel error in blocks without lens or arc light; at 1σ² the sky, with any faint
source in it, is gone. So at 0.5 bpp the block-adaptive DCT keeps the evidence by discarding the
sky. The retuned version gives pixel error more weight (0.25 instead of 4 on the evidence term); it
loses much of the evidence and saves little of the sky. The training and validation lenses come
from the same simulator and are centred in their stamps. DCT rates are ideal code lengths;
JPEG-2000 rates are real bytes. Full tables: [`docs/adaptive_pilot.md`](docs/adaptive_pilot.md),
from `python scripts/adaptive_pilot.py` (about four minutes on 4 cores).

## Tests

```bash
pytest tests
```

The tests check the subhalo masses against the paper, that the mosaics round-trip,
that dithered quantization error is uniform and unbiased, the Rice bit counts, that
s⊥ is orthogonal to the Jacobian, that R_F for quantization matches the closed form,
that JPEG-2000 hits its target rate, the mass-resolved floor inversion, the pull
summary, the population lens generator, the paired crops and signal-preserving
loss of the learned codec, and the inverse decoder of the linear codec.

## Citation and licence

If you use this code, please cite the paper (Sil 2026). BSD 3-Clause licence;
see `LICENSE`.
