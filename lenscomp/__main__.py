"""Command-line entry point: python -m lenscomp {train,sweep,analyse,figures}."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .lens import CONFIGS

Q_VALUES = (0.25, 0.5, 1, 2, 4, 8)
J2K_RATES = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
LAMBDAS = (0.5, 2.0, 8.0)
LEARNED_CONFIGS = ("euclid_bright", "euclid_faint")  # learned codecs trained on Euclid-like images only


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


def build_codecs(families, config, models):
    from .codecs.jpeg2000 import JPEG2000
    from .codecs.quantize import QuantizeRice

    out = {}
    if "quantize" in families:
        out["quantize"] = [QuantizeRice(Q) for Q in Q_VALUES]
    if "jpeg2000" in families:
        out["jpeg2000"] = [JPEG2000(r) for r in J2K_RATES]
    if "learned" in families and config in LEARNED_CONFIGS:
        from .codecs import learned

        for fam in ("learned-sub", "learned-smooth"):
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


def cmd_analyse(a):
    from . import analysis as A

    res = A.load_results(a.results)
    if not res:
        raise SystemExit(f"no results in {a.results} (run `python -m lenscomp sweep` first)")
    configs = [c for c in CONFIGS if A.select(res, c)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = A.floor_table(res, configs)
    text = {
        "table0_snr.md": "Raw marginalised detection significance (Section 3.1)\n\n" + A.snr_table(configs),
        "table1_quantize.md": "Table 1. Quantize + Rice, euclid_bright, b = 0.02″\n\n" + A.table1(res),
        "table2_detection_floor.md": "Table 2. 5σ minimum detectable mass (M☉) and shift in dex\n\n"
                                     + A.table2(rows, configs),
        "table3_sky_noise_rates.md": "Table 3. Rates for sky-noise pixels\n\n" + A.table3(),
    }
    for name, body in text.items():
        (out / name).write_text(body + "\n")
        print(f"\n## {name}\n\n{body}")


def cmd_figures(a):
    from . import figures as F
    from .analysis import load_results

    res = load_results(a.results)
    if not res:
        raise SystemExit(f"no results in {a.results} (run `python -m lenscomp sweep` first)")
    out = Path(a.out)
    print(F.fig1(res, out=str(out / "fig1_rate_distortion.png")))
    print(F.fig2(res, out=str(out / "fig2_pixel_vs_science.png")))
    print(F.fig3(res, out=str(out / "fig3_null_bias.png")))
    from .codecs.jpeg2000 import JPEG2000
    from .codecs.quantize import QuantizeRice
    from .detection import LensSetup

    codecs = [("Quantize+Rice, q = 2σ", QuantizeRice(0.5)), ("JPEG-2000", JPEG2000(0.35)), ("JPEG-2000", JPEG2000(2.0))]
    p = model_path(a.models, "learned-sub", 2.0)
    if p.exists():
        from .codecs import learned

        codecs.append(("Learned (NC-sub)", learned.LearnedCodec(learned.load_params(p), "λ=2")))
    print(F.fig4(LensSetup("euclid_bright"), codecs, out=str(out / "fig4_images.png")))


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
    t.set_defaults(func=cmd_train)

    s = sp.add_parser("sweep", help="measure R_F and beta for every codec setting")
    s.add_argument("--configs", default=",".join(CONFIGS))
    s.add_argument("--families", default="quantize,jpeg2000,learned")
    s.add_argument("--models", default="data/models")
    s.add_argument("--n-real", type=int, default=2048)
    s.add_argument("--n-boot", type=int, default=300)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results")
    s.set_defaults(func=cmd_sweep)

    an = sp.add_parser("analyse", help="detection floor and tables")
    an.add_argument("--results", default="results")
    an.add_argument("--out", default="tables")
    an.set_defaults(func=cmd_analyse)

    f = sp.add_parser("figures", help="figures 1-4")
    f.add_argument("--results", default="results")
    f.add_argument("--models", default="data/models")
    f.add_argument("--out", default="figures")
    f.set_defaults(func=cmd_figures)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
