import numpy as np
import pytest

from lenscomp.codecs.base import from_mosaics, run_codec, to_mosaics
from lenscomp.codecs.quantize import QuantizeRice, dequantize, predicted_retention, quantize
from lenscomp.codecs.rice import rice_bits
from lenscomp.cosmology import subhalo_mass
from lenscomp.detection import LensSetup
from lenscomp.experiment import measure, noise_draws


@pytest.fixture(scope="module")
def setup():
    return LensSetup("euclid_bright")


def test_subhalo_masses_match_paper():
    expected = {0.01: 2.7e8, 0.02: 7.5e8, 0.04: 2.1e9, 0.08: 6.0e9}
    for b, m in expected.items():
        assert subhalo_mass(b) == pytest.approx(m, rel=0.02)


def test_mosaic_roundtrip():
    x = np.random.default_rng(0).standard_normal((128, 64, 64))
    assert np.array_equal(from_mosaics(to_mosaics(x), 64), x)


def test_dithered_quantization_error_is_uniform_and_unbiased():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((256, 256)) * 5
    ints, u = quantize(x, 0.5, rng)
    err = dequantize(ints, u, 0.5) - x
    assert abs(err.mean()) < 3e-3
    assert err.var() == pytest.approx(0.5**2 / 12, rel=0.02)
    assert np.abs(err).max() <= 0.25 + 1e-12


def test_rice_bits_basic():
    zeros = np.zeros((4, 65), dtype=np.int64)
    # seeds + 2 all-zero blocks of headers per row
    assert rice_bits(zeros) == 4 * (32 + 2 * 5)
    noisy = np.random.default_rng(2).integers(-8, 8, (16, 512))
    assert 3 < rice_bits(noisy) / noisy.size < 7


def test_marginalised_signal_is_orthogonal_to_jacobian(setup):
    t = setup.template(0.02)
    proj = setup.jac.T @ t.s_perp.ravel()
    assert np.abs(proj).max() < 1e-8 * np.abs(setup.jac).max() * t.snr
    assert 0 < t.snr < np.linalg.norm(t.s)


def test_quantization_matches_closed_form(setup):
    noise = noise_draws(512, 64, seed=5)
    m = measure(setup, QuantizeRice(0.5), noise, b_values=(0.02,), n_boot=100)
    v = m.per_b["0.02"]
    assert abs(v["R_F"] - predicted_retention(2.0)) < 3 * v["R_F_err"] + 0.01
    assert abs(v["beta"]) < 0.05
    assert v["raw_T_check"] == pytest.approx(v["snr_raw"], rel=1e-6)


def test_jpeg2000_hits_target_rate(setup):
    from lenscomp.codecs.jpeg2000 import JPEG2000

    x = setup.mu0 + noise_draws(64, 64, seed=6)
    _, bpp = run_codec(JPEG2000(1.0), x)
    assert bpp == pytest.approx(1.0, rel=0.05)


def _rice_bits_reference(ints):
    """Straightforward per-block Rice cost, written independently of rice_bits."""
    total = 0
    for row in ints:
        total += 32
        m = [2 * int(v) if v >= 0 else -2 * int(v) - 1 for v in np.diff(row)]
        for i in range(0, len(m), 32):
            blk = m[i:i + 32]
            if max(blk) == 0:
                total += 5
                continue
            best = min(sum((v >> k) + 1 + k for v in blk) for k in range(26))
            total += 5 + min(best, 32 * len(blk))
    return total


@pytest.mark.parametrize("shape,scale", [((3, 100), 3), ((5, 33), 1), ((2, 1), 2), ((4, 64), 1000), ((7, 97), 0.3)])
def test_rice_bits_match_reference(shape, scale):
    x = np.round(np.random.default_rng(3).standard_normal(shape) * scale).astype(np.int64)
    assert rice_bits(x) == _rice_bits_reference(x)


def test_to_mosaics_rejects_partial_mosaic():
    with pytest.raises(ValueError):
        to_mosaics(np.zeros((65, 8, 8)))


def test_min_mass_inverts_and_does_not_extrapolate():
    from lenscomp.analysis import min_mass

    mass = np.geomspace(1e8, 1e10, 50)
    snr = 5.0 * (mass / 1e9) ** 0.75
    assert min_mass(mass, snr, 1.0) == pytest.approx(1e9, rel=1e-6)
    # halving the Fisher information raises the floor by 2^(1/(2*0.75))
    assert min_mass(mass, snr, 0.5) == pytest.approx(1e9 * 2 ** (1 / 1.5), rel=1e-6)
    assert np.isnan(min_mass(mass, snr, 1e-4))  # floor above the grid
    assert np.isnan(min_mass(mass, snr * 1e3, 1.0))  # floor below the grid


def test_retention_at_rate_does_not_extrapolate():
    from lenscomp.analysis import retention_at_rate

    bpp, rf = np.array([0.5, 1.0, 2.0]), np.array([0.4, 0.6, 0.8])
    assert retention_at_rate(bpp, rf, np.sqrt(2.0)) == pytest.approx(0.7)
    assert retention_at_rate(bpp, rf, 2.05) == pytest.approx(0.8)
    assert np.isnan(retention_at_rate(bpp, rf, 3.0))
    assert np.isnan(retention_at_rate(bpp, rf, 0.3))


def test_learned_weights_roundtrip(tmp_path):
    learned = pytest.importorskip("lenscomp.codecs.learned")
    p = learned.init_params(seed=4)
    path = tmp_path / "w.npz"
    learned.save_params(p, path)
    q = learned.load_params(path)
    import jax

    for a, b in zip(jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(q)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
