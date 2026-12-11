"""Flat Lambda-CDM distances and the truncated-SIS subhalo mass (Section 3.1)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

C_KM_S = 299792.458
G_MPC_MSUN = 4.30091727e-9  # G in Mpc (km/s)^2 / Msun
ARCSEC = np.pi / 180.0 / 3600.0


def comoving_distance(z: float, h0: float = 70.0, om: float = 0.3) -> float:
    """Line-of-sight comoving distance in Mpc for flat LCDM."""
    integrand = lambda zp: 1.0 / np.sqrt(om * (1 + zp) ** 3 + (1 - om))
    return C_KM_S / h0 * quad(integrand, 0.0, z)[0]


def angular_diameter_distances(z_l: float, z_s: float, h0: float = 70.0, om: float = 0.3):
    """Return (D_l, D_s, D_ls) in Mpc."""
    dc_l = comoving_distance(z_l, h0, om)
    dc_s = comoving_distance(z_s, h0, om)
    return dc_l / (1 + z_l), dc_s / (1 + z_s), (dc_s - dc_l) / (1 + z_s)


def sigma_crit_dl2(z_l: float = 0.5, z_s: float = 2.0, h0: float = 70.0, om: float = 0.3) -> float:
    """Sigma_cr * D_l^2 in solar masses per steradian."""
    d_l, d_s, d_ls = angular_diameter_distances(z_l, z_s, h0, om)
    sigma_cr = C_KM_S**2 / (4 * np.pi * G_MPC_MSUN) * d_s / (d_l * d_ls)  # Msun / Mpc^2
    return sigma_cr * d_l**2


def tidal_radius(b: float, theta_e: float) -> float:
    """r_t = sqrt(b * theta_E), all in arcsec."""
    return np.sqrt(b * theta_e)


def subhalo_mass(b, theta_e: float = 1.2, z_l: float = 0.5, z_s: float = 2.0) -> np.ndarray:
    """Total mass M = pi Sigma_cr D_l^2 b r_t of a truncated SIS (b in arcsec)."""
    b = np.asarray(b, dtype=float)
    r_t = tidal_radius(b, theta_e)
    return np.pi * sigma_crit_dl2(z_l, z_s) * (b * ARCSEC) * (r_t * ARCSEC)
