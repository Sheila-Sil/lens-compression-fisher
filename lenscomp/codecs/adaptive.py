"""Block-adaptive evidence-weighted DCT: a baseline with no training objective.

`dct.evidence_steps` gives every 8x8 block the same quantizer steps. Here each block of the
noisy image is sorted into one of five activity levels by its low-frequency AC energy, and
each level has its own steps and entropy tables. Bits can then follow the arcs. The level of
every block is sent as side information and its cost is counted in the rate.

Steps follow the same rule as `evidence_steps`, applied per level: quantization noise in
frequency k of a block at level j has weight 1/64^2 + weight * p_jk, where p_jk is the mean
share of the unit template in that frequency of one such block. With a single level this is
the evidence-weighted DCT. Rates are ideal code lengths, as in `dct.py`.
"""

from __future__ import annotations

import numpy as np

from .base import Codec
from .dct import BLOCK, block_dct, block_idct

NF = BLOCK * BLOCK
ORDER = np.add.outer(np.arange(BLOCK), np.arange(BLOCK)).ravel()
LOW = (ORDER > 0) & (ORDER <= 4)  # low-frequency AC coefficients
THRESHOLDS = (2.0, 5.0, 20.0, 100.0)  # mean energy in sigma^2; pure noise gives 1


def _flat(x):
    """(N, n, n) -> (N, blocks, 64) DCT coefficients."""
    c = block_dct(np.asarray(x, np.float64))
    return c.reshape(len(c), -1, NF)


def block_levels(c: np.ndarray, thresholds=THRESHOLDS) -> np.ndarray:
    """Activity level of every block from its coefficients, shape (N, blocks)."""
    return np.digitize((c[:, :, LOW] ** 2).mean(2), thresholds)


class AdaptiveDCTCodec(Codec):
    per_cutout = True
    family = "adaptive_dct"

    def __init__(self, weight: float, scale: float, train_images: np.ndarray, templates: np.ndarray,
                 thresholds=THRESHOLDS, half_range: int = 4096, label: str | None = None):
        """train_images: noisy stamps; templates: the unit s_perp of each. thresholds=() turns
        the adaptation off."""
        self.thresholds, self.half = tuple(thresholds), half_range
        self.label = label or f"weight {weight:g}, scale {scale:g}"
        n = len(self.thresholds) + 1
        c, u = _flat(train_images), _flat(templates)
        level = block_levels(c, self.thresholds)
        count = np.bincount(level.ravel(), minlength=n)
        nblocks = c.shape[1]
        w = np.stack([1 / (nblocks * NF) + weight * (u[level == j] ** 2).sum(0) / max(count[j], 1)
                      for j in range(n)])
        self.steps = scale * np.sqrt((1 + weight) / (nblocks * NF) / w)
        self.side_bits = -np.log2((count + 0.5) / (count + 0.5).sum()) if n > 1 else np.zeros(1)
        size = 2 * half_range + 1
        tail = np.exp(-np.abs(np.arange(size) - half_range) / 50.0)
        tail /= tail.sum()
        self.bits = np.empty((n, NF, size))
        for j in range(n):
            k = self._index(c[level == j], self.steps[j])
            for f in range(NF):
                h = np.bincount(k[:, f] + half_range, minlength=size)
                self.bits[j, f] = -np.log2((h + 10.0 * tail) / (h.sum() + 10.0))

    def _index(self, c, steps):
        k = np.round(c / steps).astype(int)
        if k.size and np.abs(k).max() > self.half:
            raise ValueError("coefficient outside the entropy table; raise half_range")
        return k

    def compress_batch(self, cutouts: np.ndarray):
        c = _flat(cutouts)
        level = block_levels(c, self.thresholds)
        steps = self.steps[level]
        k = self._index(c, steps)
        bits = self.bits[level[:, :, None], np.arange(NF), k + self.half].sum() + self.side_bits[level].sum()
        m = cutouts.shape[-1] // BLOCK
        return block_idct((k * steps).reshape(len(c), m, m, BLOCK, BLOCK)), float(bits)
