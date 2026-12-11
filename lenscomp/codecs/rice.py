"""Exact bit count of fpack-style Rice coding, and zero-order entropy.

Each row is one tile: the first pixel is stored as a 32-bit seed, the remaining
pixels are coded as first differences in blocks of 32 samples. Differences are
zigzag-mapped to non-negative integers; each block carries a 5-bit header giving
the split parameter k and codes every value m as a unary prefix (m >> k) + 1 bits
plus k low bits. k is chosen per block to minimise the block's length, as fpack
does adaptively. (fpack's special low/high-entropy block codes are included: k = 0
blocks of all zeros cost only the header, and a raw block costs 32 bits/sample.)
"""

from __future__ import annotations

import numpy as np

BLOCK = 32
SEED_BITS = 32
HEADER_BITS = 5
MAX_K = 25


def _zigzag(d: np.ndarray) -> np.ndarray:
    return np.where(d >= 0, 2 * d, -2 * d - 1).astype(np.int64)


def rice_bits(ints: np.ndarray) -> int:
    """Total bits to Rice-code a 2-D integer array row by row."""
    ints = np.asarray(ints, dtype=np.int64)
    if ints.ndim != 2:
        raise ValueError("expected a 2-D array")
    nrow, ncol = ints.shape
    total = nrow * SEED_BITS
    m = _zigzag(np.diff(ints, axis=1))  # (nrow, ncol-1)
    n = m.shape[1]
    nblk = -(-n // BLOCK)
    pad = nblk * BLOCK - n
    valid = np.ones((nrow, nblk * BLOCK), dtype=bool)
    if pad:
        m = np.pad(m, ((0, 0), (0, pad)))
        valid[:, n:] = False
    m = m.reshape(nrow, nblk, BLOCK)
    valid = valid.reshape(nrow, nblk, BLOCK)
    count = valid.sum(-1)
    ks = np.arange(MAX_K + 1)
    cost = ((m[..., None] >> ks) * valid[..., None]).sum(axis=2) + count[..., None] * (1 + ks)
    best = cost.min(axis=-1)
    best = np.minimum(best, count * 32)  # raw (high-entropy) block
    best = np.where((m * valid).max(-1) == 0, 0, best)  # all-zero (low-entropy) block
    return int(total + (best + HEADER_BITS).sum())


def entropy_bits_per_pixel(ints: np.ndarray) -> float:
    """Zero-order (empirical) entropy of the integer values, bits per pixel."""
    _, counts = np.unique(np.asarray(ints).ravel(), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())
