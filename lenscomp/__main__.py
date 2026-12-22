"""Command-line entry point:
python -m lenscomp {train,sweep,analyse,figures,check-quantize,population,population-summary,pilot,decoder-test}."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .lens import CONFIGS

Q_VALUES = (0.25, 0.5, 1, 2, 4, 8)
J2K_RATES = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
LAMBDAS = (0.5, 2.0, 8.0, 32.0)
LEARNED_CONFIGS = ("euclid_bright", "euclid_faint")  # learned codecs trained on Euclid-like images only
SHORTCUT_RATES = (3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.2, 0.1)
SIGNAL_WEIGHT = 7.0  # mu of the signal-preserving loss (NC-signal): MSE / signal distortion of the base model on training crops (6.6)
POP_CODECS = (("quantize", 1.0), ("quantize", 0.5), ("jpeg2000", 0.35), ("jpeg2000", 0.5), ("jpeg2000", 1.0),
              ("jpeg2000", 2.0), ("learned-sub", 2.0), ("learned-signal", 2.0))


def model_path(models, family, lam):
    return Path(models) / f"{family}_lam{lam:g}.npz"


# --------------------------------------------------------------------------- #
def cmd_train(a):
    from .codecs import learned
    from .training_data import make_training_set

    data = Path(a.data) / f"training_n{a.n_train}_seed{a.seed}.npz"
    if data.exists():
        d = np.load(data)
        smooth, sub = d["smooth"], d["sub"]
    else:
        print(f"rendering {a.n_train} training stamps ...", flush=True)
        smooth, sub = make_training_set(a.n_train, seed=a.seed)
        data.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(data, smooth=smooth, sub=sub)

    base_steps = int(15000 * a.steps_scale)
    ft_steps = int(3000 * a.steps_scale)
    base_file = Path(a.models) / "base_lam2.npz"
    if base_file.exists():
        base = learned.load_params(base_file)
    else:
        print(f"base model: {base_steps} steps at lambda = 2 on smooth lenses", flush=True)
        base = learned.train(smooth, 2.0, base_steps, 4e-4, seed=a.seed)
        learned.save_params(base, base_file)
    for family, images in (("learned-sub", sub), ("learned-smooth", smooth)):
        for lam in LAMBDAS:
            out = model_path(a.models, family, lam)
            if out.exists():
                continue
            print(f"{family}: fine-tune {ft_steps} steps at lambda = {lam:g}", flush=True)
            p = learned.train(images, lam, ft_steps, 1.5e-4, params=base, seed=a.seed + 1)
            learned.save_params(p, out)
    # NC-signal: same images, steps and schedule as NC-sub, plus the signal-preserving term
    for lam in LAMBDAS:
        out = model_path(a.models, "learned-signal", lam)
        if out.exists():
            continue
        print(f"learned-signal: fine-tune {ft_steps} steps at lambda = {lam:g}, mu = {a.signal_weight:g}", flush=True)
        p = learned.train(sub, lam, ft_steps, 1.5e-4, params=base, seed=a.seed + 1,
                          paired=smooth, signal_weight=a.signal_weight)
        learned.save_params(p, out)


def build_codecs(families, config, models):
    from .codecs.jpeg2000 import JPEG2000
    from .codecs.quantize import QuantizeRice

    out = {}
    if "quantize" in families:
        out["quantize"] = [QuantizeRice(Q) for Q in Q_VALUES]
    if "jpeg2000" in families:
        out["jpeg2000"] = [JPEG2000(r) for r in J2K_RATES]
    learned_fams = [f for f in ("learned-sub", "learned-smooth") if "learned" in families or f in families]
    if "learned-signal" in families:
        learned_fams.append("learned-signal")
    if learned_fams and config in LEARNED_CONFIGS:
        from .codecs import learned

        for fam in learned_fams:
            paths = [(lam, model_path(models, fam, lam)) for lam in LAMBDAS]
            missing = [str(p) for _, p in paths if not p.exists()]
            if missing:
                raise SystemExit(f"missing trained models (run `python -m lenscomp train`): {missing}")
            out[fam] = [learned.LearnedCodec(learned.load_params(p), f"λ={lam:g}", fam) for lam, p in paths]
    return out


def cmd_sweep(a):
    from .detection import LensSetup
    from .experiment import measure, noise_draws

    for config in a.configs.split(","):
        setup = LensSetup(config)
        noise = noise_draws(a.n_real, setup.inst.npix, seed=a.seed)  # shared by every codec
        print(f"[{config}] subhalo at {setup.sub_xy}, raw SNR(b=0.02) = {setup.template(0.02).snr:.2f}", flush=True)
        for fam, codecs in build_codecs(a.families.split(","), config, a.models).items():
            rows = []
            for c in codecs:
                t = time.time()
                m = measure(setup, c, noise, n_boot=a.n_boot, seed=a.seed)
                rf = m.per_b["0.02"]
                print(f"  {fam:15s} {c.label:9s} {m.bpp:5.2f} bpp  R_F(0.02) = {rf['R_F']:.3f} ± {rf['R_F_err']:.3f}"
                      f"  beta = {rf['beta']:+.2f}  ({time.time() - t:.0f}s)", flush=True)
                rows.append(m.to_dict())
            out = Path(a.out) / config / f"{fam}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rows, indent=1))


def _load_seed_runs(root):
    from . import analysis as A

    runs = {}
    for d in sorted(Path(root).glob("seed*")):
        res = A.load_results(d)
        if res:
            runs[int(d.name[4:])] = res
    return runs


def cmd_analyse(a):
    from . import analysis as A

    res = A.load_results(a.results)
    if not res:
        raise SystemExit(f"no results in {a.results} (run `python -m lenscomp sweep` first)")
    configs = [c for c in CONFIGS if A.select(res, c)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = A.floor_table(res, configs)
    seed_runs = _load_seed_runs(a.quantize_seeds) if a.quantize_seeds else {}
    text = {
        "table0_snr.md": "Raw marginalised detection significance (Section 3.1)\n\n" + A.snr_table(configs),
        "table1_quantize.md": "Table 1. Quantize + Rice, euclid_bright, b = 0.02″\n\n" + A.table1(res),
        "table1_check_systematic.md": "Check of Table 1: measured vs closed-form R_F for every Quantize + Rice "
                                      "setting\n\n" + A.table1_check(res, seed_runs),
        "table2_detection_floor.md": "Table 2. 5σ minimum detectable mass (M☉) and shift in dex\n\n"
                                     + A.table2(rows, configs),
        "table2_check_shortcut.md": "Floor shift from mass-resolved R_F(M) vs the mass-averaged shortcut\n\n"
                                    + A.shortcut_check(A.floor_table(res, configs, rates=SHORTCUT_RATES), configs),
        "table_mass_dependence.md": "Mass dependence of R_F for every codec setting\n\n"
                                    + A.mass_dependence_table(res, configs),
        "table3_sky_noise_rates.md": "Table 3. Rates for sky-noise pixels\n\n" + A.table3(),
        "table_learned_equal_rate.md": "R_F at b = 0.02″ interpolated to common bit rates\n\n"
                                       + A.equal_rate_table(res, configs),
        "summary_learned.md": "Learned codecs: R_F per configuration and subhalo strength\n\n"
                              + A.learned_summary(res, configs),
    }
    for name, body in text.items():
        (out / name).write_text(body + "\n")
        print(f"\n## {name}\n\n{body}")


def cmd_check_quantize(a):
    """Repeat the Quantize + Rice sweep with independent noise and dither seeds."""
    from .detection import LensSetup
    from .experiment import measure, noise_draws

    build = build_codecs(["quantize"], None, None)["quantize"]
    for seed in [int(x) for x in a.seeds.split(",")]:
        for config in a.configs.split(","):
            out = Path(a.out) / f"seed{seed}" / config / "quantize.json"
            if out.exists():
                continue
            setup = LensSetup(config)
            noise = noise_draws(a.n_real, setup.inst.npix, seed=seed)
            rows = [measure(setup, c, noise, n_boot=a.n_boot, seed=seed).to_dict() for c in build]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rows, indent=1))
            print(f"  seed {seed} {config}: done", flush=True)


def _population_codecs(models):
    from .codecs.jpeg2000 import JPEG2000
    from .codecs.quantize import QuantizeRice

    out = []
    for fam, x in POP_CODECS:
        if fam == "quantize":
            out.append(QuantizeRice(x))
        elif fam == "jpeg2000":
            out.append(JPEG2000(x))
        else:
            from .codecs import learned

            p = model_path(models, fam, x)
            if not p.exists():
                raise SystemExit(f"missing trained model {p} (run `python -m lenscomp train`)")
            out.append(learned.LearnedCodec(learned.load_params(p), f"λ={x:g}", fam))
    return out


def cmd_population(a):
    from .population import run_population

    run_population(_population_codecs(a.models), a.n_lenses, a.out, n_real=a.n_real, n_boot=a.n_boot, seed=a.seed)


def cmd_population_summary(a):
    from .population import load_population, population_tables

    lenses = load_population(a.results)
    if not lenses:
        raise SystemExit(f"no lenses in {a.results} (run `python -m lenscomp population` first)")
    body = population_tables(lenses)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table4_population.md").write_text("Table 4. Lens population\n\n" + body + "\n")
    print(body)


def cmd_figures(a):
    from . import figures as F
    from .analysis import load_results

    res = load_results(a.results)
    if not res:
        raise SystemExit(f"no results in {a.results} (run `python -m lenscomp sweep` first)")
    out = Path(a.out)
    print(F.fig1(res, out=str(out / "fig1_rate_distortion.png")))
    print(F.fig2(res, out=str(out / "fig2_pixel_vs_science.png")))
    from .codecs.jpeg2000 import JPEG2000
    from .codecs.quantize import QuantizeRice
    from .detection import LensSetup

    codecs = [("Quantize+Rice, q = 2σ", QuantizeRice(0.5)), ("JPEG-2000", JPEG2000(0.35)), ("JPEG-2000", JPEG2000(2.0))]
    p = model_path(a.models, "learned-sub", 2.0)
    if p.exists():
        from .codecs import learned

        codecs.append(("Learned (NC-sub)", learned.LearnedCodec(learned.load_params(p), "λ=2")))
    print(F.fig3(LensSetup("euclid_bright"), codecs, out=str(out / "fig3_images.png")))
    print(F.fig4(res, out=str(out / "fig4_null_bias.png")))
    from .population import load_population

    lenses = load_population(a.population)
    if lenses:
        print(F.fig5(lenses, out=str(out / "fig5_population_bias.png")))


PILOT_Q = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
PILOT_LAMBDAS = (0.7, 1.0, 2.0, 4.0, 8.0)
PILOT_POP_LAMBDAS = (1.0, 2.0)


def cmd_pilot(a):
    """Fixed DCT baseline and DCT-initialised linear codec (transform pilot)."""
    from .codecs import learned, linear
    from .codecs.dct import DCTCodec
    from .codecs.jpeg2000 import JPEG2000
    from .detection import LensSetup
    from .experiment import measure, noise_draws
    from .population import load_population, population_tables, run_population

    out = Path(a.out)
    sub = _training_subs(a)

    dct = {q: DCTCodec(q, sub[:4000]) for q in PILOT_Q}
    lin = {}
    for lam in PILOT_LAMBDAS:
        t = time.time()
        print(f"linear codec: {a.steps} steps at lambda = {lam:g}", flush=True)
        p = linear.train(sub, lam, a.steps, seed=a.seed)
        learned.save_params(p, out / "models" / f"linear_lam{lam:g}.npz")
        lin[lam] = linear.LinearCodec(p, f"λ={lam:g}")
        print(f"  trained in {time.time() - t:.0f}s", flush=True)
    j2k = {r: JPEG2000(r) for r in (1.0, 1.5, 2.0)}

    lines = ["Transform pilot: R_F and null bias at b = 0.02″", "",
             "| Lens | Codec | Setting | Rate (bpp) | Pixel MSE (σ²) | R_F | β |", "|---|---|---|---|---|---|---|"]
    for config in a.configs.split(","):
        setup = LensSetup(config)
        noise = noise_draws(a.n_real, setup.inst.npix, seed=a.seed)
        rows = []
        for c in (*j2k.values(), *dct.values(), *lin.values()):
            m = measure(setup, c, noise, n_boot=a.n_boot, seed=a.seed)
            v = m.per_b["0.02"]
            rows.append(m.to_dict())
            lines.append(f"| {config} | {c.family} | {c.label} | {m.bpp:.2f} | {m.mse_input:.3f} | "
                         f"{v['R_F']:.3f} ± {v['R_F_err']:.3f} | {v['beta']:+.2f} ± {v['beta_err']:.2f} |")
            print(lines[-1], flush=True)
        f = out / config / "pilot.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rows, indent=1))
        (out / "pilot_sweep.md").write_text("\n".join(lines) + "\n")

    codecs = [j2k[1.0], j2k[1.5], dct[2.5], *(lin[x] for x in PILOT_POP_LAMBDAS)]
    run_population(codecs, a.n_lenses, out / "population", n_real=a.n_pop, n_boot=100, seed=a.seed)
    body = population_tables(load_population(out / "population"))
    (out / "pilot_population.md").write_text("Transform pilot: lens population\n\n" + body + "\n")
    print(body)


def _training_subs(a):
    """The training stamps with subhaloes, rendered once and cached."""
    from .training_data import make_training_set

    data = Path(a.data) / f"training_n{a.n_train}_seed{a.seed}.npz"
    if data.exists():
        return np.load(data)["sub"]
    print(f"rendering {a.n_train} training stamps ...", flush=True)
    smooth, sub = make_training_set(a.n_train, seed=a.seed)
    data.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data, smooth=smooth, sub=sub)
    return sub


def cmd_decoder_test(a):
    """Null bias of the DCT-start codec with its trained decoder and with S = A^-1."""
    from .codecs import learned, linear
    from .detection import LensSetup
    from .population import load_population, population_tables, random_lens, run_population

    params = {}
    for lam in PILOT_POP_LAMBDAS:
        f = Path(a.models) / f"linear_lam{lam:g}.npz"
        if not f.exists():
            print(f"linear codec: {a.steps} steps at lambda = {lam:g}", flush=True)
            learned.save_params(linear.train(_training_subs(a), lam, a.steps, seed=a.seed), f)
        params[lam] = linear.load_params(f)

    codecs = []
    for lam, p in params.items():
        codecs.append(linear.LinearCodec(p, f"λ={lam:g}, trained decoder"))
        codecs.append(linear.LinearCodec(linear.with_inverse_decoder(p), f"λ={lam:g}, inverse decoder"))
    out = Path(a.out)
    run_population(codecs, a.n_lenses, out / "population", n_real=a.n_real, n_boot=100, seed=a.seed)
    lenses = load_population(out / "population")

    lines = ["Decoder test: trained decoder against S = A⁻¹", "", population_tables(lenses), "",
             "Null bias predicted from the trained transform alone, ŝ⊥ᵀ(SAμ₀ − μ₀), against the measured β "
             "(lenses with raw SNR ≥ 2 at b = 0.02″):", "",
             "| Setting | Correlation | RMS β | RMS (β − prediction) |", "|---|---|---|---|"]
    rows = []
    for L in lenses:
        if L["measurements"][0]["per_b"]["0.02"]["snr_raw"] < 2:
            continue
        inst, lens, xy = random_lens(L["index"], a.seed)
        setup = LensSetup(inst.name, inst=inst, params=lens, sub_xy=xy)
        rows.append([(L["measurements"][2 * j]["per_b"]["0.02"]["beta"],
                      linear.shrinkage_bias(p, setup.mu0, setup.template(0.02).unit))
                     for j, p in enumerate(params.values())])
    for j, lam in enumerate(params):
        beta, pred = np.array([r[j] for r in rows]).T
        lines.append(f"| λ={lam:g}, trained decoder | {np.corrcoef(beta, pred)[0, 1]:.3f} | "
                     f"{np.sqrt(np.mean(beta**2)):.3f} | {np.sqrt(np.mean((beta - pred) ** 2)):.3f} |")
    body = "\n".join(lines)
    (out / "decoder_test.md").write_text(body + "\n")
    print(body)


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(prog="lenscomp", description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)

    t = sp.add_parser("train", help="render training set and train the learned codecs")
    t.add_argument("--data", default="data")
    t.add_argument("--models", default="data/models")
    t.add_argument("--n-train", type=int, default=12000)
    t.add_argument("--steps-scale", type=float, default=1.0, help="multiply all step counts")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--signal-weight", type=float, default=SIGNAL_WEIGHT, help="mu for the NC-signal loss")
    t.set_defaults(func=cmd_train)

    s = sp.add_parser("sweep", help="measure R_F and beta for every codec setting")
    s.add_argument("--configs", default=",".join(CONFIGS))
    s.add_argument("--families", default="quantize,jpeg2000,learned,learned-signal")
    s.add_argument("--models", default="data/models")
    s.add_argument("--n-real", type=int, default=2048)
    s.add_argument("--n-boot", type=int, default=300)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results")
    s.set_defaults(func=cmd_sweep)

    an = sp.add_parser("analyse", help="detection floor and tables")
    an.add_argument("--results", default="results")
    an.add_argument("--out", default="tables")
    an.add_argument("--quantize-seeds", default="results/quantize_seeds",
                    help="output of check-quantize (skipped if missing)")
    an.set_defaults(func=cmd_analyse)

    f = sp.add_parser("figures", help="figures 1-5")
    f.add_argument("--results", default="results")
    f.add_argument("--models", default="data/models")
    f.add_argument("--population", default="results_population", help="population results (Figure 5)")
    f.add_argument("--out", default="figures")
    f.set_defaults(func=cmd_figures)

    q = sp.add_parser("check-quantize", help="repeat the Quantize + Rice sweep with other seeds (Table 1 check)")
    q.add_argument("--configs", default=",".join(CONFIGS))
    q.add_argument("--seeds", default="1,2,3,4,5,6,7,8")
    q.add_argument("--n-real", type=int, default=2048)
    q.add_argument("--n-boot", type=int, default=300)
    q.add_argument("--out", default="results/quantize_seeds")
    q.set_defaults(func=cmd_check_quantize)

    pp = sp.add_parser("population", help="R_F and beta over random lenses and subhalo positions")
    pp.add_argument("--models", default="data/models")
    pp.add_argument("--n-lenses", type=int, default=50)
    pp.add_argument("--n-real", type=int, default=512)
    pp.add_argument("--n-boot", type=int, default=100)
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--out", default="results_population")
    pp.set_defaults(func=cmd_population)

    ps = sp.add_parser("population-summary", help="Table 4 from the population results")
    ps.add_argument("--results", default="results_population")
    ps.add_argument("--out", default="tables")
    ps.set_defaults(func=cmd_population_summary)

    pl = sp.add_parser("pilot", help="fixed-DCT baseline and DCT-initialised linear codec")
    pl.add_argument("--data", default="data")
    pl.add_argument("--n-train", type=int, default=12000)
    pl.add_argument("--steps", type=int, default=4000)
    pl.add_argument("--configs", default=",".join(CONFIGS))
    pl.add_argument("--n-real", type=int, default=2048)
    pl.add_argument("--n-boot", type=int, default=300)
    pl.add_argument("--n-lenses", type=int, default=50)
    pl.add_argument("--n-pop", type=int, default=512)
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--out", default="pilot")
    pl.set_defaults(func=cmd_pilot)

    dt = sp.add_parser("decoder-test", help="null bias with the trained decoder and with its exact inverse")
    dt.add_argument("--data", default="data")
    dt.add_argument("--models", default="pilot/models", help="pilot weights (trained here if missing)")
    dt.add_argument("--n-train", type=int, default=12000)
    dt.add_argument("--steps", type=int, default=4000)
    dt.add_argument("--n-lenses", type=int, default=50)
    dt.add_argument("--n-real", type=int, default=512)
    dt.add_argument("--seed", type=int, default=0)
    dt.add_argument("--out", default="pilot/decoder_test")
    dt.set_defaults(func=cmd_decoder_test)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
