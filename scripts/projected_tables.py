"""Paired comparison on the 50 test lenses for the projected-loss pilot.

Reads pilot/projected/test/<objective>_l<lambda>_s<seed>/pop (each objective at two lambdas
that bracket 1 bpp), JPEG-2000 at several rates, and the earlier DCT-start codec with its
inverse decoder. For every lens R_F is interpolated in rate to 1 bpp; differences are paired
by lens and averaged over seeds, and the interval is a bootstrap over lenses.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lenscomp.population import load_population

T = Path("pilot/projected/test")
RATE = 1.0


def grab(pop, j=0, b="0.02"):
    L = load_population(pop)
    m = [x["measurements"][j] for x in L]
    return {k: np.array([v["per_b"][b][k] for v in m]) for k in ("R_F", "beta", "beta_err", "snr_raw")} | {
        "bpp": np.array([v["bpp"] for v in m]), "mse": np.array([v["mse_input"] for v in m])}


def scatter(d, ok):
    return np.sqrt(max(np.var(d["beta"][ok], ddof=1) - np.mean(d["beta_err"][ok] ** 2), 0))


def at_rate(curves, key, rate):
    """Per-lens linear interpolation in rate."""
    x = np.array([c["bpp"] for c in curves]); y = np.array([c[key] for c in curves])
    out = []
    for i in range(x.shape[1]):
        o = np.argsort(x[:, i])
        out.append(np.interp(rate, x[o, i], y[o, i]))
    return np.array(out)


def main():
    j2k = [grab(T / "j2k/pop", j) for j in range(5)]
    ok = j2k[1]["snr_raw"] >= 2
    out = [f"Projected-loss pilot: {ok.sum()} of 50 test lenses with raw SNR >= 2 at b = 0.02″", "",
           "| Codec | Seed | Rate (bpp, median) | R_F median | β scatter | Pixel MSE (σ²) |", "|---|---|---|---|---|---|"]
    row = lambda n, s, d: out.append(f"| {n} | {s} | {np.median(d['bpp']):.2f} | {np.median(d['R_F'][ok]):.3f} | "
                                     f"{scatter(d, ok):.2f} | {np.median(d['mse']):.2f} |")
    for r, d in zip((0.75, 1, 1.25, 1.5, 2), j2k):
        row(f"JPEG-2000 {r:g} bpp", "–", d)
    old = [grab("pilot/decoder_test/population", j) for j in (1, 3)]
    for lam, d in zip((1, 2), old):
        row(f"Pilot 2 codec (inverse decoder), λ={lam}", 0, d)
    dct = [grab(T / "dct/pop", j) for j in range(4)]
    for n, d in zip(("Evidence-weighted DCT, scale 2.2", "Evidence-weighted DCT, scale 3", "Plain DCT, q=3σ", "Plain DCT, q=3.6σ"), dct):
        row(n + " (no training)", "–", d)
    runs = {}
    for d in sorted(T.glob("*_l*_s*")):
        o, l, s = d.name.split("_")
        if len(list((d / "pop").glob("lens*.json"))) < 50:
            print(f"skipping unfinished run {d.name}", file=sys.stderr)
            continue
        c = grab(d / "pop")
        runs.setdefault(o, {}).setdefault(int(s[1:]), []).append(c)
        row(f"{o}, λ={l[1:]}", s[1:], c)
    base = at_rate(j2k, "R_F", RATE)[ok]
    ref_old = at_rate(old, "R_F", RATE)[ok]
    rng = np.random.default_rng(0)
    boot = rng.integers(0, ok.sum(), (10000, ok.sum()))
    out += ["", f"At {RATE:g} bpp (interpolated per lens, averaged over seeds). Differences are paired by lens; 95% bootstrap over lenses.", "",
            "| Codec | R_F median | per-seed medians | median ΔR_F vs JPEG-2000 | lenses better | median ΔR_F vs Pilot 2 codec |",
            "|---|---|---|---|---|---|"]

    def ci(d):
        q = np.percentile(np.median(d[boot], axis=1), [2.5, 97.5])
        return f"{np.median(d):+.3f} ({q[0]:+.3f} to {q[1]:+.3f})"
    out.append(f"| JPEG-2000 | {np.median(base):.3f} | – | – | – | {ci(base - ref_old)} |")
    out.append(f"| Pilot 2 codec | {np.median(ref_old):.3f} | – | {ci(ref_old - base)} | {(ref_old > base).sum()}/{ok.sum()} | – |")
    sc = {}
    for n, c in (("Plain DCT", dct[2:]), ("Evidence-weighted DCT", dct[:2])):
        m = sc[n] = at_rate(c, "R_F", RATE)[ok]
        out.append(f"| {n} (no training) | {np.median(m):.3f} | – | {ci(m - base)} | {(m > base).sum()}/{ok.sum()} | {ci(m - ref_old)} |")
    for o, seeds in runs.items():
        per = np.array([at_rate(c, "R_F", RATE)[ok] for c in seeds.values() if len(c) > 1])
        m = per.mean(0)
        sc[o] = m
        out.append(f"| {o} | {np.median(m):.3f} | {', '.join(f'{np.median(p):.3f}' for p in per)} | {ci(m - base)} | "
                   f"{(m > base).sum()}/{ok.sum()} | {ci(m - ref_old)} |")
    out += ["", "Other paired differences at the same rate:", "", "| Comparison | median ΔR_F | lenses better |", "|---|---|---|"]
    for a, b in (("nu", "pixel"), ("mu", "full"), ("nu", "full"), ("nu", "Evidence-weighted DCT")):
        if a in sc and b in sc:
            d = sc[a] - sc[b]
            out.append(f"| {a} − {b} | {ci(d)} | {(d > 0).sum()}/{ok.sum()} |")
    out += ["", "β scatter and pixel MSE at 1 bpp (interpolated in rate between the two settings; seeds averaged):", "",
            "| Codec | β scatter | Pixel MSE (σ²) |", "|---|---|---|"]

    def at1(c, f):
        x = [np.median(d["bpp"]) for d in c]
        o = np.argsort(x)
        return np.interp(RATE, np.array(x)[o], np.array([f(d) for d in c])[o])
    for n, cs in [("JPEG-2000", [j2k]), ("Pilot 2 codec", [old]), ("Plain DCT", [dct[2:]]), ("Evidence-weighted DCT", [dct[:2]])] + [
            (o, [c for c in v.values() if len(c) > 1]) for o, v in runs.items()]:
        out.append(f"| {n} | {np.mean([at1(c, lambda d: scatter(d, ok)) for c in cs]):.2f} | "
                   f"{np.mean([at1(c, lambda d: np.median(d['mse'])) for c in cs]):.2f} |")
    txt = "\n".join(out) + "\n"
    Path("docs/projected_pilot.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
