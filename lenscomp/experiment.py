"""Information retention R_F and null bias beta for one codec setting (Section 3.4).

For every codec setting we compress N noisy realisations at each subhalo strength,
including b = 0. Noise draws are paired across strengths and codecs, so the signal
response Delta T = T_b - T_0 is almost free of noise:

    R_F  = (mean(Delta T) / sd(T_0))^2 / (||s_perp|| / sd(T_raw))^2
    beta = mean(T_0,compressed - T_0,raw) / sd(T_raw)

Uncertainties are bootstrap resamples of the cutouts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .codecs.base import Codec, run_codec
from .detection import LensSetup

B_VALUES = (0.01, 0.02, 0.04, 0.08)


@dataclass
class Measurement:
    config: str
    family: str
    label: str
    bpp: float
    mse_input: float  # pixel MSE of decoded vs uncompressed input, sigma^2
    mse_truth: float  # pixel MSE of decoded vs noise-free image, sigma^2
    per_b: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def noise_draws(n: int, npix: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, npix, npix))


def _retention(t0, tb, raw0, snr):
    sd_raw = raw0.std(ddof=1)
    return (np.mean(tb - t0) / t0.std(ddof=1)) ** 2 / (snr / sd_raw) ** 2


def _bias(t0, raw0):
    return np.mean(t0 - raw0) / raw0.std(ddof=1)


def measure(setup: LensSetup, codec: Codec, noise: np.ndarray, b_values=B_VALUES,
            n_boot: int = 300, seed: int = 0) -> Measurement:
    b_all = (0.0, *b_values)
    raw_T, comp_T = {}, {}  # (template b, image b) -> statistic per realisation
    bits = mse_in = mse_true = 0.0
    for b_img in b_all:
        truth = setup.image(b_img)
        data = truth + noise
        dec, bpp = run_codec(codec, data, seed=seed)
        bits += bpp
        mse_in += np.mean((dec - data) ** 2)
        mse_true += np.mean((dec - truth) ** 2)
        templates = b_values if b_img == 0 else (b_img,)
        for bt in templates:
            raw_T[bt, b_img] = setup.statistic(data, bt)
            comp_T[bt, b_img] = setup.statistic(dec, bt)
    n = len(b_all)
    m = Measurement(setup.config, codec.family, codec.label, bits / n, mse_in / n, mse_true / n)

    rng = np.random.default_rng(seed + 7)
    boot = rng.integers(0, len(noise), (n_boot, len(noise)))
    for b in b_values:
        tpl = setup.template(b)
        t0, tb, r0 = comp_T[b, 0.0], comp_T[b, b], raw_T[b, 0.0]
        rf_boot = [_retention(t0[i], tb[i], r0[i], tpl.snr) for i in boot]
        beta_boot = [_bias(t0[i], r0[i]) for i in boot]
        m.per_b[f"{b:g}"] = {
            "b": b,
            "mass": tpl.mass,
            "snr_raw": tpl.snr,
            "R_F": float(_retention(t0, tb, r0, tpl.snr)),
            "R_F_err": float(np.std(rf_boot)),
            "beta": float(_bias(t0, r0)),
            "beta_err": float(np.std(beta_boot)),
            "raw_T_check": float(np.mean(raw_T[b, b] - r0)),  # should equal snr_raw
        }
    return m
