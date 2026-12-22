"""Pilot codec: learned linear 8x8 transform initialised at the DCT, with the same
mean-scale hyperprior as `learned.py`.

The transform starts from a known good solution instead of random convolutions, and
training is free to move away from it. The loss is R + lambda * MSE, as for NC-sub.

Trained on pixel error, the decoder S shrinks some spatial frequencies more than others:
S A is not the identity, so even without quantization an image mu becomes S A mu. Equal
shrinkage would be a change of brightness, which the lens model absorbs. Unequal
shrinkage has a component along the subhalo template that depends on the lens, which is
a null bias.
`with_inverse_decoder` sets S = A^-1 after training, and `shrinkage_bias` predicts
the bias of the trained decoder from this argument alone.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import optax

from . import learned as L
from .base import Codec

HYPER_SCALE = 8.0  # latents are divided by this before the hyper-analysis


def dct_matrix() -> np.ndarray:
    k, n = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    c = np.sqrt(2 / 8) * np.cos(np.pi * (2 * n + 1) * k / 16)
    c[0] /= np.sqrt(2)
    return np.einsum("ai,bj->abij", c, c).reshape(64, 64)  # (frequency, pixel)


def init_params(step: float, seed: int = 0):
    ref = L.init_params(seed)
    d = jnp.asarray(dct_matrix(), jnp.float32)
    return {"A": d, "S": d.T, "loggain": jnp.full(64, -np.log(step), jnp.float32),
            "ha": ref["ha"], "hs": ref["hs"], "z_loc": ref["z_loc"], "z_logscale": ref["z_logscale"]}


def forward(p, x, key=None):
    B, n, _ = x.shape
    m = n // 8
    gain = jnp.exp(p["loggain"])
    b = x.reshape(B, m, 8, m, 8).transpose(0, 1, 3, 2, 4).reshape(B, m, m, 64)
    y = (b @ p["A"].T) * gain
    # signed square root keeps the wide range of DC coefficients in reach of the hyper-network
    h = jnp.sign(y) * (jnp.sqrt(jnp.abs(y) + 1.0) - 1.0)
    z = L.hyper_analysis(p, h / HYPER_SCALE * 4.0)
    if key is None:
        z_hat = jnp.round(z - p["z_loc"]) + p["z_loc"]
        z_rate = z_hat
    else:
        k1, key = jax.random.split(key)
        z_hat = L._ste_round(z - p["z_loc"]) + p["z_loc"]
        z_rate = z + jax.random.uniform(k1, z.shape, minval=-0.5, maxval=0.5)
    mean, scale = L.hyper_synthesis(p, z_hat)
    y_hat = jnp.round(y - mean) + mean if key is None else L._ste_round(y - mean) + mean
    y_rate = y_hat if key is None else y + jax.random.uniform(key, y.shape, minval=-0.5, maxval=0.5)
    bits = L._gauss_bits(y_rate - mean, scale).sum((1, 2, 3)) + L._logistic_bits(p, z_rate).sum((1, 2, 3))
    r = (y_hat / gain) @ p["S"].T
    return r.reshape(B, m, m, 8, 8).transpose(0, 1, 3, 2, 4).reshape(B, n, n), bits


def train(images, lam: float, steps: int, peak_lr: float = 1e-3, batch: int = 16, crop: int = 64,
          seed: int = 0, log_every: int = 1000):
    # high-rate optimum for unit white noise: D = 1 / (2 ln2 lambda), D = step^2 / 12
    step0 = float(np.sqrt(12 * min(0.72 / lam, 0.5)))
    params = init_params(step0, seed)
    sched = optax.warmup_cosine_decay_schedule(0.0, peak_lr, max(1, steps // 20), steps, peak_lr * 0.01)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    state = opt.init(params)

    def loss_fn(p, x, key):
        xhat, bits = forward(p, x, key)
        rate, mse = bits.mean() / (crop * crop), jnp.mean((xhat - x) ** 2)
        return rate + lam * mse, (rate, mse)

    @jax.jit
    def step(p, s, x, key):
        (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, x, key)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, aux

    rng, key = np.random.default_rng(seed), jax.random.PRNGKey(seed + 1)
    for i in range(steps):
        key, sub = jax.random.split(key)
        params, state, (rate, mse) = step(params, state, jnp.asarray(L._augment_crops(rng, images, batch, crop)), sub)
        if log_every and (i % log_every == 0 or i == steps - 1):
            print(f"  step {i:6d}  rate {float(rate):.3f} bpp  mse {float(mse):.3f}", flush=True)
    return params


def load_params(path):
    """Load linear-codec weights written by learned.save_params."""
    ref, treedef = jax.tree_util.tree_flatten(init_params(1.0))
    with np.load(path, allow_pickle=False) as d:
        leaves = [d[f"leaf_{i:03d}"] for i in range(len(d.files))]
    if len(leaves) != len(ref) or any(a.shape != b.shape for a, b in zip(leaves, ref)):
        raise ValueError(f"{path}: weights do not match the linear codec")
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(v) for v in leaves])


def with_inverse_decoder(params):
    """Same encoder and entropy model (so the same bits), decoder replaced by A^-1."""
    return {**params, "S": jnp.asarray(np.linalg.inv(np.asarray(params["A"], np.float64)), jnp.float32)}


def shrinkage_bias(params, mu0: np.ndarray, unit: np.ndarray) -> float:
    """Null bias predicted from the transform alone: unit . (S A mu0 - mu0), in sigma."""
    n = mu0.shape[-1]
    m = n // 8
    b = np.asarray(mu0, np.float64).reshape(m, 8, m, 8).transpose(0, 2, 1, 3).reshape(m, m, 64)
    sa = np.asarray(params["S"], np.float64) @ np.asarray(params["A"], np.float64)
    d = (b @ sa.T - b).reshape(m, m, 8, 8).transpose(0, 2, 1, 3).reshape(n, n)
    return float(d.ravel() @ unit)


_eval = jax.jit(lambda p, x: forward(p, x, None))


class LinearCodec(Codec):
    per_cutout = True
    family = "linear"

    def __init__(self, params, label: str, chunk: int = 256):
        self.params, self.label, self.chunk = params, label, chunk

    def compress_batch(self, cutouts):
        out, bits = [], 0.0
        for i in range(0, len(cutouts), self.chunk):
            xhat, b = _eval(self.params, jnp.asarray(cutouts[i:i + self.chunk], jnp.float32))
            out.append(np.asarray(xhat, np.float64))
            bits += float(b.sum())
        return np.concatenate(out), bits
