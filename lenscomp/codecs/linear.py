"""Pilot codec: learned linear 8x8 transform initialised at the DCT, with the same
mean-scale hyperprior as `learned.py`.

The transform starts from a known good solution instead of random convolutions, and
training is free to move away from it. The loss is R + lambda * MSE, as for NC-sub.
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
