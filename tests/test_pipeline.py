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


def test_min_mass_resolved_reduces_to_shortcut_for_constant_retention():
    from lenscomp.analysis import min_mass, min_mass_resolved

    mass = np.geomspace(1e8, 1e10, 60)
    snr = 5.0 * (mass / 1e9) ** 1.0
    m_meas = np.array([3e8, 1e9, 3e9])
    for r in (1.0, 0.5, 0.2):
        m, extrap = min_mass_resolved(mass, snr, m_meas, np.full(3, r))
        assert m == pytest.approx(min_mass(mass, snr, r), rel=1e-3)
        assert not extrap


def test_min_mass_resolved_uses_retention_at_the_floor():
    from lenscomp.analysis import min_mass_resolved

    mass = np.geomspace(1e8, 1e10, 400)
    snr = 5.0 * (mass / 1e9)
    m_meas = np.array([1e8, 1e10])
    rf = np.array([0.01, 1.0])  # R_F = (M / 1e10) in log-log
    # sqrt(M/1e10) * 5 M/1e9 = 5  ->  M^1.5 = 1e9 * 1e5  ->  M = 1e14^(1/1.5)
    m, _ = min_mass_resolved(mass, snr, m_meas, rf)
    assert m == pytest.approx(1e14 ** (1 / 1.5), rel=1e-3)


def test_pull_summary():
    from lenscomp.analysis import pull_summary

    pulls = [{"pred": 0.5, "meas": 0.5 + 0.01 * z, "err": 0.01} for z in (-2.5, -1.5, -0.5, 0.5, 1.5)]
    s = pull_summary(pulls)
    assert (s["n"], s["within1"], s["within2"], s["within3"], s["n_below"]) == (5, 2, 4, 5, 3)
    assert s["mean_pull"] == pytest.approx(-0.5)


def test_random_lens_is_reproducible_and_subhalo_on_arc():
    from lenscomp.lens import Renderer
    from lenscomp.population import random_lens

    a, b = random_lens(3, seed=0), random_lens(3, seed=0)
    assert a[1] == b[1] and a[2] == b[2]
    inst, params, (x, y) = a
    r = Renderer(inst, params)
    arc = r.render(components=("source",))
    X, Y = r.pixel_coords
    iy, ix = np.unravel_index(np.argmin((X - x) ** 2 + (Y - y) ** 2), X.shape)
    assert arc[iy, ix] > 0.3 * arc.max()


def test_custom_lens_setup_matches_default():
    from lenscomp.lens import CONFIGS, LensParams

    a = LensSetup("euclid_bright")
    b = LensSetup("x", inst=CONFIGS["euclid_bright"], params=LensParams(), sub_xy=a.sub_xy)
    assert np.array_equal(a.mu0, b.mu0)
    assert b.template(0.02).snr == pytest.approx(a.template(0.02).snr)


def test_paired_crops_are_identical_and_signal_loss_trains():
    learned = pytest.importorskip("lenscomp.codecs.learned")
    rng = np.random.default_rng(0)
    x0 = rng.standard_normal((8, 64, 64)).astype(np.float32)
    x1 = x0 + 1.0
    c1, c0 = learned._augment_crops(np.random.default_rng(1), (x1, x0), 4, 32)
    assert np.allclose(c1 - c0, 1.0)
    # same RNG stream as an unpaired call, so MSE-only training is unchanged
    assert np.array_equal(learned._augment_crops(np.random.default_rng(1), x1, 4, 32), c1)
    p = learned.train(x1, 2.0, 2, 1e-4, batch=4, paired=x0, signal_weight=10.0, log_every=0)
    assert learned.forward(p, x1[:1])[0].shape == (1, 64, 64)
    with pytest.raises(ValueError):
        learned.train(x1, 2.0, 1, 1e-4, signal_weight=1.0)


def test_dct_codec_error_is_bounded_and_rate_falls_with_step():
    from lenscomp.codecs.dct import DCTCodec, block_dct, block_idct

    x = np.random.default_rng(0).standard_normal((32, 64, 64)) * 3
    assert np.allclose(block_idct(block_dct(x)), x)
    fine, coarse = DCTCodec(1.0, x), DCTCodec(3.0, x)
    d1, b1 = run_codec(fine, x)
    d3, b3 = run_codec(coarse, x)
    assert np.mean((d1 - x) ** 2) == pytest.approx(1 / 12, rel=0.05)
    assert b3 < b1


def test_linear_codec_starts_at_the_dct():
    pytest.importorskip("jax")
    from lenscomp.codecs import linear
    from lenscomp.codecs.dct import block_dct

    c = linear.dct_matrix()
    assert np.allclose(c @ c.T, np.eye(64))
    x = np.random.default_rng(1).standard_normal((2, 64, 64))
    assert np.allclose(x[0, :8, :8].ravel() @ c.T, block_dct(x)[0, 0, 0].ravel())
    p = linear.train(x.astype(np.float32), 2.0, 2, batch=2, log_every=0)
    out, bits = linear.LinearCodec(p, "test").compress_batch(x)
    assert out.shape == x.shape and bits > 0


def test_inverse_decoder_keeps_the_bits_and_removes_the_shrinkage_bias(setup, tmp_path):
    pytest.importorskip("jax")
    from lenscomp.codecs import learned, linear

    p = linear.init_params(0.5)
    unit = setup.template(0.02).unit
    # shrinking every frequency equally is a change of brightness, which the lens model absorbs
    assert abs(linear.shrinkage_bias({**p, "S": 0.8 * p["S"]}, setup.mu0, unit)) < 1e-3
    # shrinking high frequencies more, as training on MSE does, is not absorbed
    k = np.add.outer(np.arange(8), np.arange(8)).ravel()
    p["S"] = p["S"] * np.asarray(1 - 0.3 * k / k.max(), np.float32)
    noise = noise_draws(256, 64, seed=3)
    x = setup.mu0 + noise
    out, bits = linear.LinearCodec(p, "shrunk").compress_batch(x)
    q = linear.with_inverse_decoder(p)
    out_inv, bits_inv = linear.LinearCodec(q, "inverse").compress_batch(x)

    pred = linear.shrinkage_bias(p, setup.mu0, unit)
    beta, beta_inv = (((d - x).reshape(256, -1) @ unit).mean() for d in (out, out_inv))
    assert abs(pred) > 0.1
    assert beta == pytest.approx(pred, abs=0.05)
    assert abs(beta_inv) < 0.05
    assert abs(linear.shrinkage_bias(q, setup.mu0, unit)) < 1e-3
    assert bits_inv == bits

    learned.save_params(q, tmp_path / "w.npz")
    assert np.array_equal(linear.load_params(tmp_path / "w.npz")["S"], q["S"])


def test_projected_loss_ignores_what_the_lens_model_absorbs():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from lenscomp.codecs import linear, projected

    pairs = projected.make_pairs(2, seed=1, workers=1)
    mu0, s, q, u = (jnp.asarray(a) for a in pairs)
    assert np.allclose(np.einsum("bik,bi->bk", pairs[2], pairs[3]), 0, atol=1e-4)  # u is orthogonal to J
    p = linear.init_params(0.5)
    p.pop("S")
    key = jax.random.PRNGKey(0)
    full = projected.loss_terms(p, mu0, s, q, u, key, "full")
    mu = projected.loss_terms(p, mu0, s, q, u, key, "mu")
    assert full[:2] == mu[:2]
    assert 0 < float(mu[2]) < float(full[2])

    trained = projected.train(pairs, 1.0, "nu", 1.0, steps=2, batch=2, log_every=0)
    assert np.allclose(np.asarray(trained["S"]) @ np.asarray(trained["A"]), np.eye(64), atol=1e-4)
    with pytest.raises(ValueError):
        projected.train(pairs, 1.0, "other", steps=1)


def test_evidence_steps_spend_bits_where_the_templates_are():
    from lenscomp.codecs.dct import DCTCodec, evidence_steps

    y, x = np.mgrid[:64, :64]
    u = np.cos(np.pi * (2 * (x % 8) + 1) / 16)[None]  # all evidence in one low frequency
    u = u / np.linalg.norm(u)
    steps = evidence_steps(u, 4.0, 2.0)
    assert np.unravel_index(np.argmin(steps), steps.shape) == (0, 1)
    assert np.allclose(evidence_steps(u, 0.0, 2.0), 2.0)
    z = np.random.default_rng(0).standard_normal((8, 64, 64))
    out, bits = DCTCodec(steps, z, label="w").compress_batch(z)
    assert out.shape == z.shape and bits > 0


def test_adaptive_dct():
    from lenscomp.codecs.adaptive import AdaptiveDCTCodec, _flat, block_levels
    from lenscomp.codecs.dct import evidence_steps

    rng = np.random.default_rng(0)
    y, x = np.mgrid[:64, :64]
    ring = 40 * np.exp(-0.5 * ((np.hypot(x - 31.5, y - 31.5) - 14) / 2) ** 2)
    images = ring + rng.standard_normal((40, 64, 64))
    u = np.repeat((ring * np.sin(x / 3))[None], 40, 0)
    u /= np.linalg.norm(u[0])

    # one level is the evidence-weighted DCT
    flat = AdaptiveDCTCodec(4, 2.0, images, u, thresholds=())
    np.testing.assert_allclose(flat.steps[0].reshape(8, 8), evidence_steps(u, 4, 2.0), rtol=1e-6)

    c = AdaptiveDCTCodec(4, 2.0, images, u)
    dec, bits = c.compress_batch(images)
    assert dec.shape == images.shape and bits > 0
    assert (c.side_bits > 0).all()
    # error in every coefficient is at most half the step of its block's level
    steps = c.steps[block_levels(_flat(images))]
    assert np.all(np.abs(_flat(dec) - _flat(images)) <= steps / 2 + 1e-9)
    # blocks on the ring get finer steps than sky blocks
    assert c.steps[-1, 1] < c.steps[0, 1]
