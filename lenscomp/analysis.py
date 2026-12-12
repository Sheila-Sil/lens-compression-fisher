"""Detection floor and paper tables (Sections 4.1, 4.5, 5.2)."""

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


def floor_table(results, configs, rates=(3.0, 2.0, 1.5, 1.0, 0.5),
                families=("jpeg2000", "quantize", "learned-sub")):
    rows = []
    curves = {c: snr_mass_curve(LensSetup(c)) for c in configs}
    rows.append({"rate": None, "codec": "Uncompressed",
                 **{c: (min_mass(*curves[c], 1.0), 0.0) for c in configs}})
    for rate in rates:
        for fam in families:
            entry = {"rate": rate, "codec": FAMILY_NAMES[fam]}
            for c in configs:
                bpp, rf, *_ = curve(results, c, fam)
                r = retention_at_rate(bpp, rf, rate)
                m0 = min_mass(*curves[c], 1.0)
                m = min_mass(*curves[c], r) if np.isfinite(r) else np.nan
                entry[c] = (m, np.log10(m / m0) if np.isfinite(m) else np.nan)
            if any(np.isfinite(entry[c][0]) for c in configs):
                rows.append(entry)
    return rows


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
            m, d = row[c]
            cells.append("—" if not np.isfinite(m) else _sci(m) + ("" if row["rate"] is None else f" ({d:+.2f})"))
        rate = "—" if row["rate"] is None else f"{row['rate']:.1f}"
        lines.append(f"| {rate} | {row['codec']} | " + " | ".join(cells) + " |")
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
