"""Marginalised matched-filter detection statistic (Section 3.2).

s_perp = (I - J (J^T J)^{-1} J^T) s   is the part of the subhalo signal a refitted
smooth model cannot absorb, and T = s_perp^T (d - mu_0) / ||s_perp||. In raw data
with unit white noise, T ~ N(||s_perp||, 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cosmology import subhalo_mass
from .lens import CONFIGS, Instrument, LensParams, Renderer, Subhalo


def project_out(s: np.ndarray, jac: np.ndarray) -> np.ndarray:
    """Remove from s (flattened image) its component in the column span of jac."""
    qmat, _ = np.linalg.qr(jac)
    return s - qmat @ (qmat.T @ s)


@dataclass
class Template:
    b: float
    mass: float
    s: np.ndarray  # raw subhalo signal, 2-D
    s_perp: np.ndarray  # marginalised signal, 2-D
    snr: float  # ||s_perp||: raw marginalised detection significance

    @property
    def unit(self) -> np.ndarray:
        return (self.s_perp / self.snr).ravel()


class LensSetup:
    """Everything needed to simulate one lens configuration and score images.

    By default this is one of the paper's fixed configurations with the subhalo on
    the brightest arc pixel. For the lens-population study, pass an explicit
    instrument, macro model and subhalo position instead.
    """

    def __init__(self, config: str, inst: Instrument | None = None, params: LensParams | None = None,
                 sub_xy: tuple[float, float] | None = None):
        self.config = config
        self.inst = CONFIGS[config] if inst is None else inst
        self.renderer = Renderer(self.inst) if params is None else Renderer(self.inst, params)
        self.sub_xy = self.renderer.brightest_arc_pixel() if sub_xy is None else tuple(sub_xy)
        self.mu0 = self.renderer.render()
        self.jac = self.renderer.jacobian()
        self._q, _ = np.linalg.qr(self.jac)
        self._cache: dict[float, Template] = {}

    def image(self, b: float) -> np.ndarray:
        if b == 0:
            return self.mu0
        return self.renderer.render(subhalos=(Subhalo(b, *self.sub_xy),))

    def template(self, b: float) -> Template:
        if b not in self._cache:
            s = (self.image(b) - self.mu0).ravel()
            sp = s - self._q @ (self._q.T @ s)
            n = self.inst.npix
            self._cache[b] = Template(
                b=b,
                mass=float(subhalo_mass(b, self.renderer.fiducial.theta_e)),
                s=s.reshape(n, n),
                s_perp=sp.reshape(n, n),
                snr=float(np.linalg.norm(sp)),
            )
        return self._cache[b]

    def statistic(self, images: np.ndarray, b: float) -> np.ndarray:
        """T for a stack of images (..., npix, npix) using the template for strength b."""
        t = self.template(b).unit
        flat = images.reshape(*images.shape[:-2], -1)
        return (flat - self.mu0.ravel()) @ t
