"""Galaxy-galaxy lens simulator (Section 3.1).

Images are in units of the background noise sigma. A macro model (SIE + external
shear) lenses an exponential source with Gaussian clumps; a de Vaucouleurs lens
light is added. Ray tracing is done on a supersampled grid, convolved with a
Gaussian PSF and binned to detector pixels.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import fftconvolve

B_EXP = 1.678  # Sersic b_n for n = 1
B_DEV = 7.669  # Sersic b_n for n = 4


# --------------------------------------------------------------------------- #
# Instrument configurations
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Instrument:
    name: str
    pixel_scale: float  # arcsec
    psf_fwhm: float  # arcsec
    arc_peak: float  # peak of the lensed source, in sigma
    lens_peak: float = 60.0  # peak of the lens light, in sigma
    npix: int = 64
    supersample: int = 3


CONFIGS = {
    "euclid_bright": Instrument("euclid_bright", 0.10, 0.17, 40.0),
    "euclid_faint": Instrument("euclid_faint", 0.10, 0.17, 20.0),
    "rubin_bright": Instrument("rubin_bright", 0.20, 0.70, 40.0),
}


# --------------------------------------------------------------------------- #
# Model parameters
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Clump:
    dx: float  # offset from source centre, arcsec
    dy: float
    sigma: float  # arcsec
    amp: float  # relative to the disc central surface brightness


@dataclass(frozen=True)
class LensParams:
    # macro model
    theta_e: float = 1.2
    e1: float = 0.08
    e2: float = -0.05
    x0: float = 0.0
    y0: float = 0.0
    g1: float = 0.03
    g2: float = 0.01
    # source
    src_amp: float = 1.0
    src_x: float = -0.06
    src_y: float = -0.02
    src_reff: float = 0.18
    src_e1: float = 0.10
    src_e2: float = 0.05
    clumps: tuple = (Clump(0.10, -0.04, 0.04, 0.8), Clump(-0.08, 0.07, 0.05, 0.5))
    # lens light
    ll_amp: float = 1.0
    ll_reff: float = 0.8


# The 15 smooth-model nuisance parameters marginalised over (Section 3.2).
NUISANCE = (
    "theta_e", "e1", "e2", "x0", "y0", "g1", "g2",
    "src_amp", "src_x", "src_y", "src_reff", "src_e1", "src_e2",
    "ll_amp", "ll_reff",
)
FD_STEP = {"src_amp": 1e-3, "ll_amp": 1e-3}  # relative params; others: 1e-3 arcsec / unitless


@dataclass(frozen=True)
class Subhalo:
    b: float  # Einstein radius, arcsec
    x: float
    y: float


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def _e_to_q_phi(e1: float, e2: float):
    e = min(np.hypot(e1, e2), 0.9)
    return (1 - e) / (1 + e), 0.5 * np.arctan2(e2, e1)


def _rotate(x, y, phi):
    c, s = np.cos(phi), np.sin(phi)
    return c * x + s * y, -s * x + c * y


def sie_deflection(x, y, theta_e, e1, e2, x0, y0):
    """Singular isothermal ellipsoid deflection (Keeton 2001), intermediate-axis normalisation."""
    q, phi = _e_to_q_phi(e1, e2)
    xr, yr = _rotate(x - x0, y - y0, phi)
    if 1 - q < 1e-6:
        r = np.hypot(xr, yr) + 1e-12
        ax, ay = theta_e * xr / r, theta_e * yr / r
    else:
        fq = np.sqrt(1 - q**2)
        psi = np.sqrt(q**2 * xr**2 + yr**2) + 1e-12
        norm = theta_e * np.sqrt(q) / fq
        ax = norm * np.arctan(fq * xr / psi)
        ay = norm * np.arctanh(fq * yr / psi)
    return _rotate(ax, ay, -phi)


def shear_deflection(x, y, g1, g2, x0, y0):
    dx, dy = x - x0, y - y0
    return g1 * dx + g2 * dy, g2 * dx - g1 * dy


def tsis_deflection(x, y, sub: Subhalo, theta_e: float):
    """Truncated SIS: alpha = b inside r_t, b r_t / r outside (projected mass ~ b r_t)."""
    r_t = np.sqrt(sub.b * theta_e)
    dx, dy = x - sub.x, y - sub.y
    r = np.hypot(dx, dy) + 1e-12
    amp = sub.b * np.minimum(1.0, r_t / r)
    return amp * dx / r, amp * dy / r


def sersic(x, y, reff, e1, e2, bn, n):
    q, phi = _e_to_q_phi(e1, e2)
    xr, yr = _rotate(x, y, phi)
    r = np.sqrt(q * xr**2 + yr**2 / q)
    return np.exp(-bn * ((r / reff) ** (1.0 / n) - 1.0))


def source_light(bx, by, p: LensParams):
    dx, dy = bx - p.src_x, by - p.src_y
    img = sersic(dx, dy, p.src_reff, p.src_e1, p.src_e2, B_EXP, 1.0) * np.exp(-B_EXP)
    for c in p.clumps:
        img = img + c.amp * np.exp(-0.5 * ((dx - c.dx) ** 2 + (dy - c.dy) ** 2) / c.sigma**2)
    return img


def lens_light(x, y, p: LensParams):
    return sersic(x - p.x0, y - p.y0, p.ll_reff, p.e1, p.e2, B_DEV, 4.0) * np.exp(B_DEV)  # 1 at centre


# --------------------------------------------------------------------------- #
# Renderer
# --------------------------------------------------------------------------- #
@dataclass
class Renderer:
    """Renders noise-free images for one instrument. Normalisations are fixed at the
    fiducial model, so amplitude parameters enter linearly (needed for Jacobians)."""

    inst: Instrument
    fiducial: LensParams = field(default_factory=LensParams)
    pad: int = 6  # detector pixels of padding for the PSF convolution

    def __post_init__(self):
        n, s, pix = self.inst.npix, self.inst.supersample, self.inst.pixel_scale
        nn = (n + 2 * self.pad) * s
        sub = pix / s
        c = (np.arange(nn) - (nn - 1) / 2) * sub
        self.xs, self.ys = np.meshgrid(c, -c)  # +y up, +x right
        sig = self.inst.psf_fwhm / 2.3548 / sub
        half = int(np.ceil(5 * sig))
        k = np.arange(-half, half + 1)
        g = np.exp(-0.5 * (k / sig) ** 2)
        self.kernel = np.outer(g, g) / g.sum() ** 2
        self.src_norm = 1.0
        self.ll_norm = 1.0
        self.src_norm = self.inst.arc_peak / self._binned(self._source_ss(self.fiducial, ())).max()
        self.ll_norm = self.inst.lens_peak / self._binned(lens_light(self.xs, self.ys, self.fiducial)).max()

    # coordinates of detector pixel centres
    @property
    def pixel_coords(self):
        n, pix = self.inst.npix, self.inst.pixel_scale
        c = (np.arange(n) - (n - 1) / 2) * pix
        return np.meshgrid(c, -c)

    def _binned(self, img_ss):
        s, n, pad = self.inst.supersample, self.inst.npix, self.pad
        conv = fftconvolve(img_ss, self.kernel, mode="same")
        m = conv.shape[0] // s
        binned = conv.reshape(m, s, m, s).mean(axis=(1, 3))
        return binned[pad:pad + n, pad:pad + n]

    def _source_ss(self, p: LensParams, subhalos):
        ax, ay = sie_deflection(self.xs, self.ys, p.theta_e, p.e1, p.e2, p.x0, p.y0)
        sx, sy = shear_deflection(self.xs, self.ys, p.g1, p.g2, p.x0, p.y0)
        ax, ay = ax + sx, ay + sy
        for sh in subhalos:
            hx, hy = tsis_deflection(self.xs, self.ys, sh, p.theta_e)
            ax, ay = ax + hx, ay + hy
        return p.src_amp * source_light(self.xs - ax, self.ys - ay, p)

    def render(self, p: LensParams | None = None, subhalos=(), components=("source", "lens")):
        p = self.fiducial if p is None else p
        img = np.zeros_like(self.xs)
        if "source" in components:
            img = img + self.src_norm * self._source_ss(p, subhalos)
        if "lens" in components:
            img = img + self.ll_norm * p.ll_amp * lens_light(self.xs, self.ys, p)
        return self._binned(img)

    def brightest_arc_pixel(self):
        arc = self.render(components=("source",))
        iy, ix = np.unravel_index(np.argmax(arc), arc.shape)
        X, Y = self.pixel_coords
        return float(X[iy, ix]), float(Y[iy, ix])

    def jacobian(self, p: LensParams | None = None, names=NUISANCE):
        """Central-difference Jacobian of the smooth image, shape (npix*npix, len(names))."""
        p = self.fiducial if p is None else p
        cols = []
        for name in names:
            h = FD_STEP.get(name, 1e-3)
            v = getattr(p, name)
            up = self.render(replace(p, **{name: v + h}))
            dn = self.render(replace(p, **{name: v - h}))
            cols.append(((up - dn) / (2 * h)).ravel())
        return np.stack(cols, axis=1)
