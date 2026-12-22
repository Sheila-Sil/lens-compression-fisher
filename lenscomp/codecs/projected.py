"""Projected-loss pilot: the linear DCT-start codec trained to protect s_perp.

The decoder is tied to the exact inverse of the encoder (S = A^-1), so the codec has no
shrinkage bias. Four objectives share everything else (data, steps, start, entropy model):

  pixel : R + lam * MSE
  full  : R + lam * [MSE + w * mean((D(x_sub) - D(x_smooth) - s)^2)]          (NC-signal's term)
  mu    : R + lam * [MSE + w * mean((P_perp (D(x_sub) - D(x_smooth) - s))^2)]
  nu    : R + lam * [MSE + w * (u . (D(x_smooth) - x_smooth))^2]              (u = unit s_perp)

P_perp = I - Q Q^T removes what the 15 smooth-model parameters absorb; Q is an orthonormal
basis of each training lens's Jacobian. With an unbiased decoder the nu term is the noise the
codec adds along u, and R_F is close to 1 / (1 + that variance).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp
import optax

from . import linear
from ..lens import CONFIGS, Renderer
from ..training_data import random_params, random_subhalos

OBJECTIVES = ("pixel", "full", "mu", "nu")


def _pair(args):
    """One training lens: noise-free smooth image, subhalo signal s, Q (npix^2, 15), unit s_perp."""
    seed, i = args
    rng = np.random.default_rng([seed, 500000 + i])  # disjoint from the population's streams
    inst, p = CONFIGS["euclid_bright"], random_params(rng)
    r = Renderer(replace(inst, arc_peak=rng.uniform(8, 60), lens_peak=rng.uniform(15, 120)), p)
    subs = ()
    while not subs:  # every pair needs a signal
        subs = random_subhalos(p, rng)
    mu0 = r.render()
    s = (r.render(subhalos=subs) - mu0).ravel()
    q, _ = np.linalg.qr(r.jacobian())
    sp = s - q @ (q.T @ s)
    f = np.float32
    return mu0.astype(f), s.reshape(mu0.shape).astype(f), q.astype(f), (sp / np.linalg.norm(sp)).astype(f)


def make_pairs(n: int, seed: int = 0, workers: int = 4):
    """(mu0, s, Q, u), each with n rows, all noise-free. `train` draws new noise at every step
    and gives both twins the same draw."""
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_pair, [(seed, i) for i in range(n)], chunksize=16)
    return tuple(np.stack(c) for c in zip(*rows))


def tie(p):
    return {**p, "S": jnp.linalg.inv(p["A"])}


def loss_terms(p, x0, s, q, u, key, objective):
    """(rate in bpp, pixel MSE, science term) for one batch of 64 x 64 stamps."""
    B, n, _ = x0.shape
    x1 = x0 + s
    xhat, bits = linear.forward(tie(p), jnp.concatenate([x1, x0]), key)
    d1, d0 = xhat[:B], xhat[B:]
    rate, mse = bits.mean() / (n * n), jnp.mean((xhat - jnp.concatenate([x1, x0])) ** 2)
    if objective == "pixel":
        return rate, mse, 0.0
    if objective == "nu":
        return rate, mse, jnp.mean(jnp.einsum("bi,bi->b", u, (d0 - x0).reshape(B, -1)) ** 2)
    e = (d1 - d0 - s).reshape(B, -1)
    if objective == "mu":
        e = e - jnp.einsum("bik,bk->bi", q, jnp.einsum("bik,bi->bk", q, e))
    return rate, mse, jnp.mean(e**2)


def train(pairs, lam: float, objective: str = "pixel", weight: float = 0.0, steps: int = 4000,
          peak_lr: float = 1e-3, batch: int = 8, seed: int = 0, log_every: int = 1000):
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    mu0, s, q, u = pairs
    step0 = float(np.sqrt(12 * min(0.72 / lam, 0.5)))
    params = linear.init_params(step0, seed)
    params.pop("S")  # tied to A
    sched = optax.warmup_cosine_decay_schedule(0.0, peak_lr, max(1, steps // 20), steps, peak_lr * 0.01)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    state = opt.init(params)

    def loss_fn(p, xb, key):
        rate, mse, sci = loss_terms(p, *xb, key, objective)
        return rate + lam * (mse + weight * sci), (rate, mse, sci)

    @jax.jit
    def step(p, st, xb, key):
        (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, xb, key)
        upd, st = opt.update(g, st, p)
        return optax.apply_updates(p, upd), st, aux

    rng, key = np.random.default_rng(seed), jax.random.PRNGKey(seed + 1)
    n = mu0.shape[-1]
    for i in range(steps):
        key, sub = jax.random.split(key)
        idx = rng.integers(0, len(mu0), batch)
        noise = rng.standard_normal((batch, n, n)).astype(np.float32)
        k, flip = int(rng.integers(4)), bool(rng.random() < 0.5)
        xb = [_augment(a[idx], n, k, flip) for a in (mu0, s, q, u)]
        xb[0] = xb[0] + noise
        xb = tuple(map(jnp.asarray, xb))
        params, state, aux = step(params, state, xb, sub)
        if log_every and (i % log_every == 0 or i == steps - 1):
            print(f"  step {i:5d}  rate {float(aux[0]):.3f}  mse {float(aux[1]):.3f}  science {float(aux[2]):.5f}",
                  flush=True)
    return tie(params)


def _augment(a, n, k, flip):
    """Same rotation and flip for images (B, n, n), flat images (B, n^2) and bases (B, n^2, 15)."""
    v = a.reshape(len(a), n, n, -1)
    v = np.rot90(v, k, axes=(1, 2))
    if flip:
        v = v[:, :, ::-1]
    return np.ascontiguousarray(v).reshape(a.shape)
