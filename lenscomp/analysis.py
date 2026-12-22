"""Detection floor and paper tables (Sections 4.1, 4.5, 5.2).

The 5σ floor is found from the mass-resolved retention R_F(M): the compressed
significance is sqrt(R_F(M)) * SNR_raw(M), with R_F interpolated in log mass
between the measured subhalo strengths. An earlier version used one
mass-averaged R_F for every mass, which is only valid where R_F does not depend
on mass; `shortcut_check` reports how far apart the two answers are.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .codecs.quantize import predicted_retention, quantize
from .codecs.rice import entropy_bits_per_pixel, rice_bits
from .detection import LensSetup

FAMILY_NAMES = {
    "quantize": "Quantize + Rice",
    "jpeg2000": "JPEG-2000",
    "learned-sub": "Learned (NC-sub)",
    "learned-smooth": "Learned (NC-smooth)",
    "learned-signal": "Learned (NC-signal)",
    "dct": "Fixed DCT",
    "linear": "Learned, DCT start",
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_results(results_dir) -> list[dict]:
    out = []
    for f in sorted(Path(results_dir).glob("*/*.json")):
        out.extend(json.loads(f.read_text()))
    return out


def select(results, config=None, family=None):
    return [r for r in results
            if (config is None or r["config"] == config) and (family is None or r["family"] == family)]


def curve(results, config, family, b=None):
    """(bpp, R_F, R_F_err, beta, beta_err, mse_input) sorted by rate. With b=None,
    R_F is averaged over subhalo strengths (it is mass-independent within errors)."""
    rows = sorted(select(results, config, family), key=lambda r: r["bpp"])
    def pick(r, key):
        vals = r["per_b"].values() if b is None else [r["per_b"][f"{b:g}"]]
        return float(np.mean([v[key] for v in vals]))
    cols = ["R_F", "R_F_err", "beta", "beta_err"]
    arr = np.array([[r["bpp"], *[pick(r, c) for c in cols], r["mse_input"]] for r in rows])
    return arr.T if len(arr) else np.zeros((6, 0))


# --------------------------------------------------------------------------- #
# Detection floor
# --------------------------------------------------------------------------- #
def snr_mass_curve(setup: LensSetup, b_grid=None):
    b_grid = np.geomspace(0.003, 0.2, 40) if b_grid is None else b_grid
    t = [setup.template(float(b)) for b in b_grid]
    return np.array([x.mass for x in t]), np.array([x.snr for x in t])


def min_mass(mass, snr, retention: float, threshold: float = 5.0) -> float:
    """Solve sqrt(R_F) * SNR_raw(M) = threshold by log-log interpolation.

    Returns NaN if the threshold is not crossed inside the mass grid, rather than
    clamping to an end point.
    """
    if not np.all(np.diff(snr) > 0):
        raise ValueError("SNR must increase with mass for the inversion to be unique")
    s = np.sqrt(max(retention, 1e-12)) * snr
    if not s[0] <= threshold <= s[-1]:
        return np.nan
    return float(np.exp(np.interp(np.log(threshold), np.log(s), np.log(mass))))


def retention_at_rate(bpp, rf, rate, tol=0.05):
    """Interpolate R_F in log rate; rates within `tol` (fractional) of the measured
    range take the end value, anything further out is not extrapolated."""
    if len(bpp) < 2 or rate < bpp.min() * (1 - tol) or rate > bpp.max() * (1 + tol):
        return np.nan
    return float(np.interp(np.log(rate), np.log(bpp), rf))


def retention_by_mass_at_rate(results, config, family, rate):
    """(masses, R_F, R_F_err) at one bit rate, one entry per measured subhalo
    strength, each interpolated in log rate (NaN outside the measured range)."""
    rows = sorted(select(results, config, family), key=lambda r: r["bpp"])
    if not rows:
        return np.array([]), np.array([]), np.array([])
    bpp = np.array([r["bpp"] for r in rows])
    keys = sorted(rows[0]["per_b"], key=float)
    mass = np.array([rows[0]["per_b"][k]["mass"] for k in keys])
    rf = np.array([retention_at_rate(bpp, np.array([r["per_b"][k]["R_F"] for r in rows]), rate) for k in keys])
    err = np.array([retention_at_rate(bpp, np.array([r["per_b"][k]["R_F_err"] for r in rows]), rate) for k in keys])
    return mass, rf, err


def min_mass_resolved(mass, snr, m_meas, rf_meas, threshold: float = 5.0, rf_floor: float = 1e-4):
    """5σ floor with mass-dependent retention.

    R_F(M) is interpolated linearly in (log M, log R_F) between the measured
    masses and held at the end values outside them. Solves
    sqrt(R_F(M)) * SNR_raw(M) = threshold at the lowest mass where it is crossed.
    Returns (M_min, extrapolated) where extrapolated flags an M_min outside the
    measured mass range; M_min is NaN if the threshold is not crossed on the grid.
    """
    ok = np.isfinite(rf_meas)
    if ok.sum() == 0:
        return np.nan, False
    lm, lr = np.log(m_meas[ok]), np.log(np.maximum(rf_meas[ok], rf_floor))
    rf = np.exp(np.interp(np.log(mass), lm, lr)) if ok.sum() > 1 else np.full(mass.shape, np.exp(lr[0]))
    s = np.sqrt(rf) * snr
    above = np.nonzero(s >= threshold)[0]
    if len(above) == 0 or above[0] == 0:
        return np.nan, False
    i = above[0]
    x = np.interp(np.log(threshold), np.log(s[i - 1:i + 1]), np.log(mass[i - 1:i + 1]))
    m = float(np.exp(x))
    return m, not (m_meas[ok].min() <= m <= m_meas[ok].max())


def floor_table(results, configs, rates=(3.0, 2.0, 1.5, 1.0, 0.5),
                families=("jpeg2000", "quantize", "learned-sub", "learned-signal")):
    """Rows of {config: (M_min, shift in dex, extrapolated?, shortcut shift in dex)}."""
    rows = []
    curves = {c: snr_mass_curve(LensSetup(c)) for c in configs}
    m0 = {c: min_mass(*curves[c], 1.0) for c in configs}
    rows.append({"rate": None, "codec": "Uncompressed", **{c: (m0[c], 0.0, False, 0.0) for c in configs}})
    for rate in rates:
        for fam in families:
            entry = {"rate": rate, "codec": FAMILY_NAMES[fam]}
            for c in configs:
                mass, rf, _ = retention_by_mass_at_rate(results, c, fam, rate)
                if not len(mass) or not np.all(np.isfinite(rf)):
                    entry[c] = (np.nan, np.nan, False, np.nan)
                    continue
                m, extrap = min_mass_resolved(*curves[c], mass, rf)
                m_short = min_mass(*curves[c], float(np.mean(rf)))
                entry[c] = (m, np.log10(m / m0[c]) if np.isfinite(m) else np.nan, extrap,
                            np.log10(m_short / m0[c]) if np.isfinite(m_short) else np.nan)
            if any(np.isfinite(entry[c][0]) for c in configs):
                rows.append(entry)
    return rows


def mass_dependence_table(results, configs, b_lo=0.01, b_hi=0.04,
                          families=("quantize", "jpeg2000", "learned-sub", "learned-smooth", "learned-signal")):
    """For every codec setting: R_F at the lowest and a higher mass, and their
    difference in units of the combined bootstrap error. Large |z| means the
    mass-averaged shortcut is not valid for that setting."""
    lines = ["| Config | Codec | Setting | Rate (bpp) | R_F(b=%g″) | R_F(b=%g″) | Difference | z |" % (b_lo, b_hi),
             "|---|---|---|---|---|---|---|---|"]
    for c in configs:
        for fam in families:
            for r in sorted(select(results, c, fam), key=lambda r: r["bpp"]):
                lo, hi = r["per_b"].get(f"{b_lo:g}"), r["per_b"].get(f"{b_hi:g}")
                if lo is None or hi is None:
                    continue
                d = hi["R_F"] - lo["R_F"]
                z = d / max(np.hypot(lo["R_F_err"], hi["R_F_err"]), 1e-12)
                lines.append(f"| {c} | {FAMILY_NAMES[fam]} | {r['label']} | {r['bpp']:.2f} | "
                             f"{lo['R_F']:.3f} ± {lo['R_F_err']:.3f} | {hi['R_F']:.3f} ± {hi['R_F_err']:.3f} | "
                             f"{d:+.3f} | {z:+.1f} |")
    return "\n".join(lines)


def shortcut_check(rows, configs):
    """Detection-floor shift from the mass-resolved R_F(M) vs the mass-averaged shortcut."""
    lines = ["| Rate (bpp) | Codec | Config | Shift, R_F(M) (dex) | Shift, mean R_F (dex) | Shortcut error (dex) |",
             "|---|---|---|---|---|---|"]
    for row in rows:
        if row["rate"] is None:
            continue
        for c in configs:
            m, d, _, ds = row[c]
            if np.isfinite(d) and np.isfinite(ds):
                lines.append(f"| {row['rate']:.1f} | {row['codec']} | {c} | {d:+.3f} | {ds:+.3f} | {ds - d:+.3f} |")
    return "\n".join(lines)


def quantize_pulls(results):
    """Pulls (measured - predicted) / error for every Quantize + Rice setting."""
    out = []
    for r in select(results, family="quantize"):
        Q = float(r["label"].split("=")[1])
        pred = predicted_retention(1 / Q)
        for k, v in r["per_b"].items():
            out.append({"config": r["config"], "Q": Q, "b": float(k), "pred": pred,
                        "meas": v["R_F"], "err": v["R_F_err"]})
    return out


def pull_summary(pulls) -> dict:
    z = np.array([(p["meas"] - p["pred"]) / p["err"] for p in pulls])
    frac = np.array([p["meas"] / p["pred"] - 1 for p in pulls])
    w = np.array([(p["pred"] / p["err"]) ** 2 for p in pulls])
    return {
        "n": len(z),
        "within1": int(np.sum(np.abs(z) <= 1)), "within2": int(np.sum(np.abs(z) <= 2)),
        "within3": int(np.sum(np.abs(z) <= 3)),
        "mean_pull": float(z.mean()), "rms_pull": float(np.sqrt(np.mean(z**2))),
        "n_below": int(np.sum(z < 0)),
        "frac_offset": float(np.sum(w * frac) / np.sum(w)), "frac_offset_err": float(1 / np.sqrt(np.sum(w))),
    }


def table1_check(results, seed_runs=None):
    """Is the small low offset in Table 1 a systematic? Summarises the pulls of the
    main sweep; with seed_runs (results of repeat sweeps with other noise and
    dither seeds), also the pulls per seed and pooled across seeds."""
    def row(name, s):
        return (f"| {name} | {s['n']} | {s['within1']} | {s['within2']} | {s['within3']} | "
                f"{s['n_below']} | {s['mean_pull']:+.2f} | {s['rms_pull']:.2f} | "
                f"{100 * s['frac_offset']:+.2f} ± {100 * s['frac_offset_err']:.2f} |")
    lines = ["| Sample | N | within 1σ | within 2σ | within 3σ | below prediction | mean pull | rms pull | "
             "weighted offset (%) |", "|---|---|---|---|---|---|---|---|---|"]
    main = quantize_pulls(results)
    lines.append(row("main sweep, all lenses", pull_summary(main)))
    for c in sorted({p["config"] for p in main}):
        lines.append(row(f"main sweep, {c}", pull_summary([p for p in main if p["config"] == c])))
    if seed_runs:
        pooled = []
        means = []
        for seed, res in sorted(seed_runs.items()):
            pl = quantize_pulls(res)
            pooled += pl
            s = pull_summary(pl)
            means.append(s["mean_pull"])
            lines.append(row(f"seed {seed}", s))
        lines.append(row(f"pooled over {len(seed_runs)} seeds", pull_summary(pooled)))
        lines.append("")
        lines.append(f"Mean pull per seed: {np.mean(means):+.2f}, scatter between seeds {np.std(means, ddof=1):.2f}.")
    lines.append("")
    lines.append("Pulls within one sweep are strongly correlated: all steps and subhalo strengths share the "
                 "same noise draws (and the same dither per mosaic), so one noise realisation moves every row "
                 "together. Independent seeds are the honest test of a systematic.")
    return "\n".join(lines)


def learned_summary(results, configs, lo=0.6, hi=1.5,
                    families=("learned-sub", "learned-smooth", "learned-signal")):
    """Ranges of R_F for the learned codecs between lo and hi bpp, per configuration
    and subhalo strength. This is where the abstract's 'per cent retained' comes from."""
    lines = ["| Config | Codec | Setting | Rate (bpp) | " + " | ".join(
        f"R_F(b={b:g}″)" for b in (0.01, 0.02, 0.04, 0.08)) + " | β(b=0.02″) |",
        "|---|---|---|---|---|---|---|---|---|"]
    lo_all, hi_all = {}, {}
    for c in configs:
        for fam in families:
            for r in sorted(select(results, c, fam), key=lambda r: r["bpp"]):
                vals = [r["per_b"][k]["R_F"] for k in sorted(r["per_b"], key=float)]
                lines.append(f"| {c} | {FAMILY_NAMES[fam]} | {r['label']} | {r['bpp']:.2f} | "
                             + " | ".join(f"{v:.3f}" for v in vals) + f" | {r['per_b']['0.02']['beta']:+.2f} |")
                if lo <= r["bpp"] <= hi:
                    key = (c, fam)
                    lo_all[key] = min(lo_all.get(key, 1), min(vals))
                    hi_all[key] = max(hi_all.get(key, 0), max(vals))
    lines.append("")
    lines.append(f"Range of R_F over all subhalo strengths for settings between {lo} and {hi} bpp:")
    lines.append("")
    for (c, fam) in sorted(lo_all):
        lines.append(f"* {c}, {FAMILY_NAMES[fam]}: {lo_all[c, fam]:.2f}–{hi_all[c, fam]:.2f}")
    return "\n".join(lines)


def equal_rate_table(results, configs, rates=(0.75, 1.0, 1.25, 1.5, 2.0), b=0.02,
                     families=("learned-sub", "learned-smooth", "learned-signal", "jpeg2000", "quantize")):
    """R_F at b for each codec family, interpolated to common bit rates (— outside a
    family's measured range). This is the fair comparison for the NC-signal loss."""
    lines = ["| Config | Rate (bpp) | " + " | ".join(FAMILY_NAMES[f] for f in families) + " |",
             "|" + "---|" * (2 + len(families))]
    for c in configs:
        for rate in rates:
            cells = []
            for fam in families:
                bpp, rf, *_ = curve(results, c, fam, b)
                v = retention_at_rate(bpp, rf, rate) if len(bpp) else np.nan
                cells.append("—" if not np.isfinite(v) else f"{v:.3f}")
            lines.append(f"| {c} | {rate:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Markdown tables
# --------------------------------------------------------------------------- #
def _sci(x):
    if not np.isfinite(x):
        return "—"
    e = int(np.floor(np.log10(x)))
    return f"{x / 10**e:.1f} × 10^{e}"


def _step(q):
    if q >= 1:
        return "σ" if q == 1 else f"{q:g}σ"
    return f"σ/{1 / q:g}"


def table1(results, config="euclid_bright", b=0.02):
    lines = ["| Step q | fpack Q | Rate (bpp) | Predicted R_F | Measured R_F |",
             "|---|---|---|---|---|"]
    for r in sorted(select(results, config, "quantize"), key=lambda r: r["bpp"]):
        Q = float(r["label"].split("=")[1])
        v = r["per_b"][f"{b:g}"]
        lines.append(f"| {_step(1 / Q)} | {Q:g} | {r['bpp']:.2f} | {predicted_retention(1 / Q):.3f} | "
                     f"{v['R_F']:.3f} ± {v['R_F_err']:.3f} |")
    return "\n".join(lines)


def table2(rows, configs):
    head = "| Rate (bpp) | Codec | " + " | ".join(configs) + " |"
    lines = [head, "|" + "---|" * (2 + len(configs))]
    for row in rows:
        cells = []
        for c in configs:
            m, d, extrap, _ = row[c]
            if not np.isfinite(m):
                cells.append("—")
                continue
            cell = _sci(m) + ("" if row["rate"] is None else f" ({d:+.2f})")
            cells.append(cell + ("†" if extrap else ""))
        rate = "—" if row["rate"] is None else f"{row['rate']:.1f}"
        lines.append(f"| {rate} | {row['codec']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("M_min solves sqrt(R_F(M)) · SNR_raw(M) = 5 with R_F interpolated in log mass between the "
                 "measured subhalo strengths. † floor lies outside the measured mass range (R_F held at the "
                 "nearest measured value).")
    return "\n".join(lines)


def table3(steps=(2.0, 1.0, 0.5, 0.25), size=512, n_frames=4, seed=11):
    """Rates for pure sky-noise pixels at equal substructure retention."""
    lines = ["| Step q | R_F | Rice (bpp) | Entropy of quantized pixels (bpp) | Gaussian test channel (bpp) |",
             "|---|---|---|---|---|"]
    rng = np.random.default_rng(seed)
    for q in steps:
        rice = ent = 0.0
        for _ in range(n_frames):
            ints, _ = quantize(rng.standard_normal((size, size)), q, rng)
            rice += rice_bits(ints) / ints.size
            ent += entropy_bits_per_pixel(ints)
        rf = predicted_retention(q)
        gauss = -0.5 * np.log2(1 - rf)
        lines.append(f"| {_step(q)} | {rf:.3f} | {rice / n_frames:.2f} | {ent / n_frames:.2f} | {gauss:.2f} |")
    return "\n".join(lines)


def snr_table(configs, b_values=(0.01, 0.02, 0.04, 0.08)):
    lines = ["| b (arcsec) | M (M☉) | " + " | ".join(f"Raw SNR, {c}" for c in configs) + " |",
             "|" + "---|" * (2 + len(configs))]
    setups = [LensSetup(c) for c in configs]
    for b in b_values:
        t = [s.template(b) for s in setups]
        lines.append(f"| {b:g} | {_sci(t[0].mass)} | " + " | ".join(f"{x.snr:.1f}" for x in t) + " |")
    return "\n".join(lines)
