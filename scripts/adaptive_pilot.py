"""Block-adaptive DCT check on validation lenses 100-129 (a few minutes on 4 cores).

Does moving bits onto the arcs help, before any network is trained? Lenses 0-49, the test
population, are never touched. Lenses 100-119 also chose the Pilot 3 loss weights; the weight
(4) is the one used there and nothing is tuned here. Writes docs/adaptive_pilot.md.
"""
import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lenscomp.codecs import projected
from lenscomp.codecs.adaptive import AdaptiveDCTCodec
from lenscomp.codecs.base import run_codec
from lenscomp.codecs.jpeg2000 import JPEG2000
from lenscomp.detection import LensSetup
from lenscomp.experiment import measure, noise_draws
from lenscomp.population import random_lens

B, WEIGHT = 0.02, 4.0
SETTINGS = {
    "JPEG-2000": (0.4, 0.5, 0.75, 1.0, 1.25),
    "Evidence-weighted DCT": (1.7, 2.3, 3.0, 4.2, 6.0),
    "Block-adaptive DCT": (1.1, 1.6, 2.2, 3.0, 4.2),
}
RATES = (1.0, 0.5)
COLS = ("bpp", "R_F", "beta", "beta_err", "mse", "sky", "snr")


def fit(args):
    name, scale = args
    kw = {"thresholds": ()} if name.startswith("Evidence") else {}
    return AdaptiveDCTCodec(WEIGHT, scale, *TRAIN, **kw)


def score(job):
    i, n_real = job
    inst, params, xy = random_lens(i, 0)
    setup = LensSetup(inst.name, inst=inst, params=params, sub_xy=xy)
    noise = noise_draws(n_real, inst.npix, seed=i)
    truth = setup.image(0.0)
    n = truth.shape[-1]
    peak = truth.reshape(n // 8, 8, n // 8, 8).max((1, 3))
    sky = np.kron(peak < 0.5, np.ones((8, 8))) > 0  # blocks with no pixel above half the noise
    rows = []
    for c in CODECS:
        m = measure(setup, c, noise, b_values=(B,), n_boot=30)
        v = m.per_b[f"{B:g}"]
        data = truth + noise[:64]
        dec, _ = run_codec(c, data)
        err = np.mean((dec - data)[:, sky] ** 2) if sky.any() else np.nan
        rows.append((m.bpp, v["R_F"], v["beta"], v["beta_err"], m.mse_input, err, v["snr_raw"]))
    return rows


def main():
    global TRAIN, CODECS
    ap = argparse.ArgumentParser()
    ap.add_argument("--lenses", type=int, default=30)
    ap.add_argument("--noise", type=int, default=512)
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/adaptive_pilot.md")
    a = ap.parse_args()

    mu0, s, _, u = projected.make_pairs(a.train, 0, a.workers)
    TRAIN = (mu0 + s + np.random.default_rng(5).standard_normal(mu0.shape), u.reshape(mu0.shape))
    fork = mp.get_context("fork")
    dct = [(n, x) for n in list(SETTINGS)[1:] for x in SETTINGS[n]]
    with fork.Pool(a.workers) as pool:
        CODECS = [JPEG2000(r) for r in SETTINGS["JPEG-2000"]] + pool.map(fit, dct, chunksize=1)
    with fork.Pool(a.workers) as pool:
        d = np.array(pool.map(score, [(100 + i, a.noise) for i in range(a.lenses)], chunksize=1))
    d = d[d[:, 0, COLS.index("snr")] >= 2]
    d = d.reshape(len(d), len(SETTINGS), -1, len(COLS))
    col = {k: d[..., j] for j, k in enumerate(COLS)}
    N = len(d)

    out = [f"Block-adaptive DCT check: {N} of {a.lenses} validation lenses (from 100) with raw SNR >= 2 at "
           f"b = {B}″; {a.noise} noise draws per lens", "",
           "Medians over lenses. Sky error is the pixel MSE in blocks without lens or arc light; 1 means "
           "the sky, noise and any faint source in it, was discarded.", "",
           "| Codec | Setting | Rate (bpp) | R_F | β scatter | Pixel MSE (σ²) | Sky error (σ²) |",
           "|---|---|---|---|---|---|---|"]
    for j, (name, xs) in enumerate(SETTINGS.items()):
        for k, x in enumerate(xs):
            g = {q: v[:, j, k] for q, v in col.items()}
            sc = np.sqrt(max(g["beta"].var(ddof=1) - np.mean(g["beta_err"] ** 2), 0))
            out.append(f"| {name} | {x:g} | {np.median(g['bpp']):.2f} | {np.median(g['R_F']):.3f} | {sc:.2f} | "
                       f"{np.median(g['mse']):.2f} | {np.nanmedian(g['sky']):.2f} |")

    out += ["", "Interpolated per lens to a common rate. Differences are paired by lens, with a 95% bootstrap "
            "interval over lenses. Lenses whose measured rates do not bracket the target are left out.", "",
            "| Rate (bpp) | Codec | R_F median | Block-adaptive minus this codec | Lenses where adaptive is better |",
            "|---|---|---|---|---|"]
    for rate in RATES:
        x = col["bpp"]
        ok = np.all((x.min(2) <= rate) & (x.max(2) >= rate), axis=1)
        at = np.full((N, len(SETTINGS)), np.nan)
        for i in np.nonzero(ok)[0]:
            for j in range(len(SETTINGS)):
                o = np.argsort(x[i, j])
                at[i, j] = np.interp(rate, x[i, j][o], col["R_F"][i, j][o])
        at = at[ok]
        boot = np.random.default_rng(0).integers(0, len(at), (10000, len(at)))
        for j, name in enumerate(SETTINGS):
            cell = "– | –"
            if name != "Block-adaptive DCT":
                df = at[:, -1] - at[:, j]
                q = np.percentile(np.median(df[boot], axis=1), [2.5, 97.5])
                cell = f"{np.median(df):+.3f} ({q[0]:+.3f} to {q[1]:+.3f}) | {(df > 0).sum()}/{len(df)}"
            out.append(f"| {rate:g} ({len(at)} lenses) | {name} | {np.median(at[:, j]):.3f} | {cell} |")
    out += ["", "JPEG-2000 rates are real codestream bytes. DCT rates are ideal code lengths and include the block levels."]
    a.out.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
