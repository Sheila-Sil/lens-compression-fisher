"""Training images for the learned codec (Section 3.3).

12,000 Euclid-like stamps with randomised macro models, sources with 0-3 clumps,
arc peak 8-60 sigma and lens peak 15-120 sigma, plus unit white noise. The same
macro models are rendered twice: without subhaloes ("smooth", used for the base
model and NC-smooth) and with 0-3 subhaloes of b log-uniform in 0.005-0.1 arcsec
near the Einstein ring ("sub", used for NC-sub).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .lens import CONFIGS, Clump, Instrument, LensParams, Renderer, Subhalo


def random_params(rng: np.random.Generator) -> LensParams:
    nclump = rng.integers(0, 4)
    clumps = tuple(
        Clump(*rng.normal(0, 0.12, 2), rng.uniform(0.02, 0.07), rng.uniform(0.2, 1.0))
        for _ in range(nclump)
    )
    return LensParams(
        theta_e=rng.uniform(0.8, 1.6),
        e1=rng.normal(0, 0.1), e2=rng.normal(0, 0.1),
        x0=rng.uniform(-0.1, 0.1), y0=rng.uniform(-0.1, 0.1),
        g1=rng.normal(0, 0.03), g2=rng.normal(0, 0.03),
        src_x=rng.uniform(-0.25, 0.25), src_y=rng.uniform(-0.25, 0.25),
        src_reff=rng.uniform(0.08, 0.35),
        src_e1=rng.normal(0, 0.15), src_e2=rng.normal(0, 0.15),
        clumps=clumps,
        ll_reff=rng.uniform(0.4, 1.2),
    )


def random_subhalos(p: LensParams, rng: np.random.Generator):
    out = []
    for _ in range(rng.integers(0, 4)):
        r = p.theta_e + rng.uniform(-0.2, 0.2)
        phi = rng.uniform(0, 2 * np.pi)
        b = np.exp(rng.uniform(np.log(0.005), np.log(0.1)))
        out.append(Subhalo(b, p.x0 + r * np.cos(phi), p.y0 + r * np.sin(phi)))
    return tuple(out)


def make_training_set(n: int = 12000, seed: int = 0, inst: Instrument | None = None):
    """Return (smooth, sub) arrays of shape (n, 64, 64), noisy, in sigma units."""
    inst = inst or CONFIGS["euclid_bright"]
    rng = np.random.default_rng(seed)
    smooth = np.empty((n, inst.npix, inst.npix), np.float32)
    sub = np.empty_like(smooth)
    for i in range(n):
        p = random_params(rng)
        arc_peak, lens_peak = rng.uniform(8, 60), rng.uniform(15, 120)
        r = Renderer(replace(inst, arc_peak=arc_peak, lens_peak=lens_peak), p)
        noise = rng.standard_normal((inst.npix, inst.npix))
        smooth[i] = r.render() + noise
        sub[i] = r.render(subhalos=random_subhalos(p, rng)) + noise
    return smooth, sub
