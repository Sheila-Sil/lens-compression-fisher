"""Lens-population study: R_F and the null bias beta over random lenses.

The main sweep uses one macro model and puts the subhalo on the brightest arc
pixel. Here every lens has its own random macro model, source, arc and lens-light
brightness (the same priors as the learned codec's training set, with the arc peak
restricted to 15-60 sigma so a subhalo is detectable at all), and its own subhalo
position, drawn uniformly over arc pixels brighter than 30 per cent of the arc
peak. All lenses use the Euclid-like instrument.

For each lens and codec setting we measure R_F at three subhalo strengths and beta,
then summarise:

  * the distribution of R_F and beta over lenses;
  * whether beta is a single constant that could be calibrated away: the
    lens-to-lens scatter of beta against its per-lens statistical error (chi^2);
  * the shift of every lens's 5 sigma floor, from its mass-resolved R_F(M), and
    the survey-level fraction of detectable subhaloes kept for a CDM-like mass
    function dn/dM ~ M^-1.9 (N(>M_min) ~ M_min^-0.9), summed over lenses.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .analysis import min_mass, min_mass_resolved, snr_mass_curve
from .detection import LensSetup
from .experiment import measure, noise_draws
from .lens import CONFIGS, Renderer
from .training_data import random_params

POP_B_VALUES = (0.01, 0.02, 0.04)
MASS_SLOPE = 1.9  # dn/dM ~ M^-1.9


def random_lens(index: int, seed: int = 0, base: str = "euclid_bright"):
    """Instrument, macro model and subhalo position for lens number `index`."""
    rng = np.random.default_rng([seed, 1000 + index])
    params = random_params(rng)
    inst = replace(CONFIGS[base], name=f"pop{index:03d}", arc_peak=float(rng.uniform(15, 60)),
                   lens_peak=float(rng.uniform(15, 120)))
    r = Renderer(inst, params)
    arc = r.render(components=("source",))
    X, Y = r.pixel_coords
    iy, ix = np.nonzero(arc > 0.3 * arc.max())
    k = rng.integers(len(iy))
    return inst, params, (float(X[iy[k], ix[k]]), float(Y[iy[k], ix[k]]))


def run_lens(index: int, codecs, n_real: int = 512, n_boot: int = 100, seed: int = 0) -> dict:
    inst, params, sub_xy = random_lens(index, seed)
    setup = LensSetup(inst.name, inst=inst, params=params, sub_xy=sub_xy)
    noise = noise_draws(n_real, inst.npix, seed=seed * 7919 + index)
    mass, snr = snr_mass_curve(setup)
    out = {
        "index": index,
        "arc_peak": inst.arc_peak, "lens_peak": inst.lens_peak,
        "params": {k: v for k, v in asdict(params).items() if k != "clumps"},
        "n_clumps": len(params.clumps),
        "sub_xy": sub_xy,
        "snr_curve": {"mass": mass.tolist(), "snr": snr.tolist()},
        "M_min_raw": min_mass(mass, snr, 1.0) if np.all(np.diff(snr) > 0) else float("nan"),
        "measurements": [],
    }
    for c in codecs:
        m = measure(setup, c, noise, b_values=POP_B_VALUES, n_boot=n_boot, seed=seed)
        out["measurements"].append(m.to_dict())
    return out


def run_population(codecs, n_lenses: int, out_dir, n_real: int = 512, n_boot: int = 100, seed: int = 0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_lenses):
        f = out_dir / f"lens{i:03d}.json"
        if f.exists():
            continue
        t = time.time()
        res = run_lens(i, codecs, n_real, n_boot, seed)
        f.write_text(json.dumps(res, indent=1))
        snr02 = res["measurements"][0]["per_b"]["0.02"]["snr_raw"]
        print(f"  lens {i:3d}: arc peak {res['arc_peak']:5.1f}σ, raw SNR(b=0.02) = {snr02:5.1f}, "
              f"M_min = {res['M_min_raw']:.2e}  ({time.time() - t:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def load_population(out_dir) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted(Path(out_dir).glob("lens*.json"))]


def _codec_key(m):
    return f"{m['family']} {m['label']}"


def summarise(lenses, b_ref: float = 0.02, min_snr: float = 0.0):
    """Per codec setting: R_F and beta distributions, beta scatter test, floor shifts.
    Lenses whose raw SNR at b_ref is below min_snr are left out of the R_F and beta
    statistics (R_F is ill-defined where there is no signal to retain)."""
    keys = [_codec_key(m) for m in lenses[0]["measurements"]]
    out = {}
    for j, key in enumerate(keys):
        rf, rf_err, beta, beta_err, bpp, dlog, kept_num, kept_den, n_extrap = [], [], [], [], [], [], 0.0, 0.0, 0
        for L in lenses:
            m = L["measurements"][j]
            v = m["per_b"][f"{b_ref:g}"]
            bpp.append(m["bpp"])
            if v["snr_raw"] >= min_snr:
                rf.append(v["R_F"])
                rf_err.append(v["R_F_err"])
                beta.append(v["beta"])
                beta_err.append(v["beta_err"])
            mass, snr = np.array(L["snr_curve"]["mass"]), np.array(L["snr_curve"]["snr"])
            m0 = L["M_min_raw"]
            ks = sorted(m["per_b"], key=float)
            m_meas = np.array([m["per_b"][k]["mass"] for k in ks])
            r_meas = np.array([m["per_b"][k]["R_F"] for k in ks])
            mc, extrap = min_mass_resolved(mass, snr, m_meas, r_meas)
            if np.isfinite(m0) and np.isfinite(mc):
                dlog.append(np.log10(mc / m0))
                kept_num += mc ** (1 - MASS_SLOPE)
                kept_den += m0 ** (1 - MASS_SLOPE)
                n_extrap += bool(extrap)
        rf, rf_err, beta, beta_err, dlog = map(np.array, (rf, rf_err, beta, beta_err, dlog))
        wb = 1 / np.maximum(beta_err, 1e-6) ** 2
        beta_w = float(np.sum(wb * beta) / np.sum(wb))
        chi2 = float(np.sum(wb * (beta - beta_w) ** 2))
        intrinsic = float(np.sqrt(max(np.var(beta, ddof=1) - np.mean(beta_err**2), 0.0)))
        out[key] = {
            "family": lenses[0]["measurements"][j]["family"], "label": lenses[0]["measurements"][j]["label"],
            "bpp_median": float(np.median(bpp)), "n": int(len(rf)),
            "R_F_median": float(np.median(rf)), "R_F_p16": float(np.percentile(rf, 16)),
            "R_F_p84": float(np.percentile(rf, 84)), "R_F_mean_err": float(np.mean(rf_err)),
            "beta_mean": float(np.mean(beta)), "beta_weighted": beta_w,
            "beta_p16": float(np.percentile(beta, 16)), "beta_p84": float(np.percentile(beta, 84)),
            "beta_min": float(beta.min()), "beta_max": float(beta.max()),
            "beta_mean_err": float(np.mean(beta_err)), "beta_chi2": chi2, "beta_dof": int(len(beta) - 1),
            "beta_intrinsic_scatter": intrinsic,
            "dlogM_median": float(np.median(dlog)) if len(dlog) else float("nan"),
            "dlogM_p16": float(np.percentile(dlog, 16)) if len(dlog) else float("nan"),
            "dlogM_p84": float(np.percentile(dlog, 84)) if len(dlog) else float("nan"),
            "n_floor": int(len(dlog)), "n_floor_extrapolated": n_extrap,
            "subhaloes_kept": float(kept_num / kept_den) if kept_den else float("nan"),
        }
    return out


def population_tables(lenses, b_ref: float = 0.02, min_snr: float = 2.0) -> str:
    from .analysis import FAMILY_NAMES

    s = summarise(lenses, b_ref, min_snr)
    snr = np.array([L["measurements"][0]["per_b"][f"{b_ref:g}"]["snr_raw"] for L in lenses])
    m0 = np.array([L["M_min_raw"] for L in lenses])
    lines = [f"{len(lenses)} random Euclid-like lenses; raw SNR at b = {b_ref:g}″: median {np.median(snr):.1f} "
             f"(16–84%: {np.percentile(snr, 16):.1f}–{np.percentile(snr, 84):.1f}); uncompressed 5σ floor: median "
             f"{np.nanmedian(m0):.2e} M☉. R_F and β use the {s[next(iter(s))]['n']} lenses with raw SNR ≥ "
             f"{min_snr:g} at b = {b_ref:g}″; floor shifts use every lens whose floor is on the mass grid.",
             "",
             "| Codec | Setting | Rate (bpp, median) | R_F median (16–84%) | β mean | β 16–84% | β range | "
             "β error per lens | χ²/dof (β constant) | intrinsic β scatter |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for v in s.values():
        lines.append(
            f"| {FAMILY_NAMES.get(v['family'], v['family'])} | {v['label']} | {v['bpp_median']:.2f} | "
            f"{v['R_F_median']:.3f} ({v['R_F_p16']:.3f}–{v['R_F_p84']:.3f}) | {v['beta_mean']:+.2f} | "
            f"{v['beta_p16']:+.2f} to {v['beta_p84']:+.2f} | {v['beta_min']:+.2f} to {v['beta_max']:+.2f} | "
            f"{v['beta_mean_err']:.2f} | {v['beta_chi2']:.0f}/{v['beta_dof']} | {v['beta_intrinsic_scatter']:.2f} |")
    lines += ["", "| Codec | Setting | Floor shift median (16–84%), dex | Lenses | of which outside measured masses | "
              "Detectable subhaloes kept (dn/dM ∝ M^-1.9) |", "|---|---|---|---|---|---|"]
    for v in s.values():
        lines.append(f"| {FAMILY_NAMES.get(v['family'], v['family'])} | {v['label']} | "
                     f"{v['dlogM_median']:+.3f} ({v['dlogM_p16']:+.3f} to {v['dlogM_p84']:+.3f}) | {v['n_floor']} | "
                     f"{v['n_floor_extrapolated']} | {100 * v['subhaloes_kept']:.0f}% |")
    lines += ["", "Floor shifts assume the null bias has been removed. A β that cannot be calibrated away "
              "shows up as χ²/dof ≫ 1: the codec's offset differs from lens to lens by more than the "
              "statistical error."]
    return "\n".join(lines)
