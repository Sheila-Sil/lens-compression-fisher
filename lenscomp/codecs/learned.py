"""Mean-scale hyperprior learned codec in JAX (Balle et al. 2018; Minnen et al. 2018,
without the autoregressive context), Section 3.3.

  analysis   : three 5x5 stride-2 convs with GDN, 64 channels -> latent y (8x down)
  hyper-an.  : 3x3 conv, ReLU, 5x5 stride-2 conv -> side latent z, 32 channels (16x down)
  hyper-syn. : predicts a Gaussian mean and scale for every element of y
  z prior    : factorised logistic, one location/scale per channel
  synthesis  : mirror of the analysis with transposed convs and inverse GDN

Training minimises R + lambda * MSE (MSE in sigma^2, R in bits per pixel), using
additive uniform noise for the rate term and a straight-through rounding estimator
for the decoder. Test-time rates are ideal code lengths -log2 p of the rounded
latents; an arithmetic coder comes within a few bytes per image of this.

Signal-preserving loss (NC-signal). The training set renders every macro model
twice with the same noise, once with and once without subhaloes, so the pair
difference s = x_sub - x_smooth is the noise-free subhalo signal. With
signal_weight = mu > 0 both images go through the codec and the loss becomes

    R + lambda * [ MSE(x_sub) + mu * mean( ((D(x_sub) - D(x_smooth)) - s)^2 ) ]

The second term penalises any change the codec makes to the subhalo signal, which
is what the matched filter measures (its mean response). It costs nothing at test
time: the codec still sees one image and the architecture is unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    import optax
    from jax.scipy.special import ndtr
except ImportError as exc:  # pragma: no cover
    raise ImportError("the learned codec needs jax and optax (see environment.yml)") from exc

from .base import Codec

C_LAT, C_HYP = 64, 32
INPUT_SCALE = 20.0  # images (in sigma) are divided by this before the network
SCALE_MIN = 0.11
P_MIN = 1e-9
DN = ("NHWC", "HWIO", "NHWC")


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
def _conv_init(key, k, cin, cout):
    w = jax.random.normal(key, (k, k, cin, cout)) * np.sqrt(2.0 / (k * k * cin))
    return {"w": w, "b": jnp.zeros(cout)}


def _gdn_init(c):
    return {"beta": jnp.ones(c), "gamma": jnp.sqrt(0.1) * jnp.eye(c)}


def conv(p, x, stride=1):
    y = jax.lax.conv_general_dilated(x, p["w"], (stride, stride), "SAME", dimension_numbers=DN)
    return y + p["b"]


def tconv(p, x, stride=2):
    y = jax.lax.conv_transpose(x, p["w"], (stride, stride), "SAME", dimension_numbers=DN)
    return y + p["b"]


def gdn(p, x, inverse=False):
    norm = jnp.sqrt(p["beta"] ** 2 + 1e-6 + (x**2) @ (p["gamma"] ** 2))
    return x * norm if inverse else x / norm


def init_params(seed: int = 0):
    ks = jax.random.split(jax.random.PRNGKey(seed), 10)
    return {
        "ga": [_conv_init(ks[0], 5, 1, C_LAT), _conv_init(ks[1], 5, C_LAT, C_LAT), _conv_init(ks[2], 5, C_LAT, C_LAT)],
        "ga_gdn": [_gdn_init(C_LAT), _gdn_init(C_LAT)],
        "gs": [_conv_init(ks[3], 5, C_LAT, C_LAT), _conv_init(ks[4], 5, C_LAT, C_LAT), _conv_init(ks[5], 5, C_LAT, 1)],
        "gs_gdn": [_gdn_init(C_LAT), _gdn_init(C_LAT)],
        "ha": [_conv_init(ks[6], 3, C_LAT, C_LAT), _conv_init(ks[7], 5, C_LAT, C_HYP)],
        "hs": [_conv_init(ks[8], 5, C_HYP, C_LAT), _conv_init(ks[9], 3, C_LAT, 2 * C_LAT)],
        "z_loc": jnp.zeros(C_HYP),
        "z_logscale": jnp.zeros(C_HYP),
    }


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def analysis(p, x):
    h = gdn(p["ga_gdn"][0], conv(p["ga"][0], x, 2))
    h = gdn(p["ga_gdn"][1], conv(p["ga"][1], h, 2))
    return conv(p["ga"][2], h, 2)


def synthesis(p, y):
    h = gdn(p["gs_gdn"][0], tconv(p["gs"][0], y), inverse=True)
    h = gdn(p["gs_gdn"][1], tconv(p["gs"][1], h), inverse=True)
    return tconv(p["gs"][2], h)


def hyper_analysis(p, y):
    return conv(p["ha"][1], jax.nn.relu(conv(p["ha"][0], y)), 2)


def hyper_synthesis(p, z):
    out = conv(p["hs"][1], jax.nn.relu(tconv(p["hs"][0], z)))
    mean, raw = jnp.split(out, 2, axis=-1)
    return mean, jnp.maximum(jax.nn.softplus(raw), SCALE_MIN)


def _ste_round(v):
    return v + jax.lax.stop_gradient(jnp.round(v) - v)


def _gauss_bits(v, scale):
    """-log2 P of the unit bin centred on v under N(0, scale)."""
    v = jnp.abs(v)
    p = ndtr((0.5 - v) / scale) - ndtr((-0.5 - v) / scale)
    return -jnp.log2(jnp.maximum(p, P_MIN))


def _logistic_bits(p, z):
    s = jnp.exp(p["z_logscale"])
    v = z - p["z_loc"]
    prob = jax.nn.sigmoid((v + 0.5) / s) - jax.nn.sigmoid((v - 0.5) / s)
    return -jnp.log2(jnp.maximum(prob, P_MIN))


def forward(p, x, key=None):
    """x: (B, H, W) in sigma units. With key: training mode (noisy rate). Returns
    (reconstruction, bits per image)."""
    xin = (x / INPUT_SCALE)[..., None]
    y = analysis(p, xin)
    z = hyper_analysis(p, y)
    if key is None:
        z_hat = jnp.round(z - p["z_loc"]) + p["z_loc"]
        z_rate = z_hat
    else:
        k1, key = jax.random.split(key)
        z_hat = _ste_round(z - p["z_loc"]) + p["z_loc"]
        z_rate = z + jax.random.uniform(k1, z.shape, minval=-0.5, maxval=0.5)
    mean, scale = hyper_synthesis(p, z_hat)
    if key is None:
        y_hat = jnp.round(y - mean) + mean
        y_rate = y_hat
    else:
        y_hat = _ste_round(y - mean) + mean
        y_rate = y + jax.random.uniform(key, y.shape, minval=-0.5, maxval=0.5)
    bits = _gauss_bits(y_rate - mean, scale).sum(axis=(1, 2, 3)) + _logistic_bits(p, z_rate).sum(axis=(1, 2, 3))
    xhat = synthesis(p, y_hat)[..., 0] * INPUT_SCALE
    return xhat, bits


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _augment_crops(rng: np.random.Generator, images, batch: int, crop: int):
    """Random crops with a random flip and rotation. `images` is one array or a
    tuple of arrays of the same shape; a tuple gets identical crops (for pairs)."""
    arrays = images if isinstance(images, tuple) else (images,)
    idx = rng.integers(0, len(arrays[0]), batch)
    n = arrays[0].shape[-1]
    ox, oy = rng.integers(0, n - crop + 1, (2, batch))
    k = rng.integers(0, 4)
    flip = rng.random() < 0.5
    outs = []
    for a in arrays:
        out = np.stack([a[i, y:y + crop, x:x + crop] for i, x, y in zip(idx, ox, oy)])
        out = np.rot90(out, k, axes=(1, 2))
        if flip:
            out = out[:, :, ::-1]
        outs.append(np.ascontiguousarray(out))
    return tuple(outs) if isinstance(images, tuple) else outs[0]


def train(images: np.ndarray, lam: float, steps: int, peak_lr: float, params=None,
          batch: int = 16, crop: int = 32, warmup: int | None = None, seed: int = 0, log_every: int = 500,
          paired: np.ndarray | None = None, signal_weight: float = 0.0):
    """Adam with linear warm-up and cosine decay. Returns trained params.

    With signal_weight > 0, `paired` must hold the subhalo-free twin of every image
    in `images` (same macro model and noise) and the signal-preserving term is
    added to the distortion (see module docstring).
    """
    if signal_weight > 0 and (paired is None or paired.shape != images.shape):
        raise ValueError("signal_weight > 0 needs `paired`, the subhalo-free twins of `images`")
    params = init_params(seed) if params is None else params
    warmup = warmup if warmup is not None else max(1, steps // 20)
    sched = optax.warmup_cosine_decay_schedule(0.0, peak_lr, warmup, steps, peak_lr * 0.01)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    state = opt.init(params)

    def loss_fn(p, x, key):
        xhat, bits = forward(p, x, key)
        rate = bits.mean() / (crop * crop)
        mse = jnp.mean((xhat - x) ** 2)
        return rate + lam * mse, (rate, mse, 0.0)

    def loss_fn_signal(p, xs, key):
        x, x0 = xs
        xhat, bits = forward(p, jnp.concatenate([x, x0]), key)
        xhat, xhat0 = xhat[:batch], xhat[batch:]
        rate = bits[:batch].mean() / (crop * crop)
        mse = jnp.mean((xhat - x) ** 2)
        sig = jnp.mean(((xhat - xhat0) - (x - x0)) ** 2)
        return rate + lam * (mse + signal_weight * sig), (rate, mse, sig)

    fn = loss_fn_signal if signal_weight > 0 else loss_fn

    @jax.jit
    def step(p, s, x, key):
        (loss, aux), g = jax.value_and_grad(fn, has_aux=True)(p, x, key)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, loss, aux

    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed + 1)
    for i in range(steps):
        key, sub = jax.random.split(key)
        if signal_weight > 0:
            xb = tuple(jnp.asarray(a) for a in _augment_crops(rng, (images, paired), batch, crop))
        else:
            xb = jnp.asarray(_augment_crops(rng, images, batch, crop))
        params, state, loss, (rate, mse, sig) = step(params, state, xb, sub)
        if log_every and (i % log_every == 0 or i == steps - 1):
            extra = f"  signal {float(sig):.4f}" if signal_weight > 0 else ""
            print(f"  step {i:6d}  loss {float(loss):.4f}  rate {float(rate):.3f} bpp  mse {float(mse):.3f}{extra}",
                  flush=True)
    return params


def save_params(params, path):
    """Save weights as a plain .npz archive (no pickle, safe to load from any source)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    leaves = jax.tree_util.tree_leaves(params)
    with open(path, "wb") as f:
        np.savez(f, **{f"leaf_{i:03d}": np.asarray(v) for i, v in enumerate(leaves)})


def load_params(path):
    """Load weights written by save_params, checking them against the architecture."""
    ref, treedef = jax.tree_util.tree_flatten(init_params())
    with np.load(path, allow_pickle=False) as d:
        leaves = [d[f"leaf_{i:03d}"] for i in range(len(d.files))]
    if len(leaves) != len(ref) or any(a.shape != b.shape for a, b in zip(leaves, ref)):
        raise ValueError(f"{path}: weights do not match the current network architecture")
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(v) for v in leaves])


# --------------------------------------------------------------------------- #
# Codec wrapper
# --------------------------------------------------------------------------- #
_eval = jax.jit(lambda p, x: forward(p, x, None))


class LearnedCodec(Codec):
    """Compresses each 64 x 64 cutout on its own (the network is fully convolutional)."""

    per_cutout = True

    def __init__(self, params, label: str, family: str = "learned", chunk: int = 256):
        self.params = params
        self.label = label
        self.family = family
        self.chunk = chunk

    def compress_batch(self, cutouts: np.ndarray):
        out, bits = [], 0.0
        for i in range(0, len(cutouts), self.chunk):
            xhat, b = _eval(self.params, jnp.asarray(cutouts[i:i + self.chunk], jnp.float32))
            out.append(np.asarray(xhat, np.float64))
            bits += float(b.sum())
        return np.concatenate(out), bits
