"""Fixed-transform baseline: 8x8 orthonormal DCT, uniform rounding, static entropy model.

Each 8x8 block becomes 64 coefficients, the same number of latents per block as the
learned codec (64 channels at 8x downsampling), but the transform is fixed and there
is no training objective. It separates two explanations for the learned codecs'
retention ceiling: a limit of 64 latents per block, or a transform that training
failed to find.

Rates are ideal code lengths under one probability table per DCT frequency. The tables
are fitted on training stamps and never see a test lens, so they are comparable to the
learned codec's entropy model (which also reports ideal code lengths).
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn

from .base import Codec

BLOCK = 8


def block_dct(x: np.ndarray) -> np.ndarray:
    """(N, n, n) -> (N, n/8, n/8, 8, 8) orthonormal DCT coefficients."""
    N, n, _ = x.shape
    m = n // BLOCK
    b = x.reshape(N, m, BLOCK, m, BLOCK).transpose(0, 1, 3, 2, 4)
    return dctn(b, axes=(3, 4), norm="ortho")


def block_idct(c: np.ndarray) -> np.ndarray:
    N, m = c.shape[:2]
    b = idctn(c, axes=(3, 4), norm="ortho")
    return b.transpose(0, 1, 3, 2, 4).reshape(N, m * BLOCK, m * BLOCK)


class DCTCodec(Codec):
    per_cutout = True
    family = "dct"

    def __init__(self, step, train_images: np.ndarray, half_range: int = 2048, label: str | None = None):
        """step: one quantizer step in sigma, or an 8 x 8 array with a step per frequency."""
        self.step = step
        self.label = label or f"q={step:g}σ"
        self.half = half_range
        k = self._index(np.asarray(train_images, np.float64)).reshape(-1, BLOCK * BLOCK)
        size = 2 * half_range + 1
        self.bits = np.empty((BLOCK * BLOCK, size))
        # A small Laplace-shaped floor gives every symbol a finite code length.
        tail = np.exp(-np.abs(np.arange(size) - half_range) / 50.0)
        tail /= tail.sum()
        for f in range(BLOCK * BLOCK):
            h = np.bincount(k[:, f] + half_range, minlength=size).astype(float)
            self.bits[f] = -np.log2((h + 10.0 * tail) / (h.sum() + 10.0))

    def _index(self, x):
        k = np.round(block_dct(x) / self.step).astype(int)
        if np.abs(k).max() > self.half:
            raise ValueError("coefficient outside the entropy table; raise half_range")
        return k

    def compress_batch(self, cutouts: np.ndarray):
        k = self._index(cutouts)
        flat = k.reshape(-1, BLOCK * BLOCK)
        bits = sum(self.bits[f][flat[:, f] + self.half].sum() for f in range(BLOCK * BLOCK))
        return block_idct(k * self.step), float(bits)


def evidence_steps(u: np.ndarray, weight: float, scale: float) -> np.ndarray:
    """Steps that share bits by where the evidence is, with no training.

    For quantization noise D_k in frequency k, MSE + weight * (u . error)^2 averages to
    sum_k D_k (1/64 + weight * p_k), where p_k is the share of the unit templates u (N, n, n)
    in frequency k. At equal slope the step goes as the inverse square root of that weight.
    """
    p = (block_dct(np.asarray(u, np.float64)) ** 2).sum((1, 2)).mean(0)
    w = 1 / 64 + weight * p
    return scale * np.sqrt(w.mean() / w)
