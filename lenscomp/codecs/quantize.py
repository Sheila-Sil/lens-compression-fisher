"""Scaled quantization with subtractive dithering plus Rice coding (fpack-like)."""

from __future__ import annotations

import numpy as np

from .base import Codec, CodecResult
from .rice import rice_bits


def quantize(x: np.ndarray, step: float, rng: np.random.Generator):
    """Subtractively dithered quantization. Returns (integers, dither)."""
    u = rng.random(x.shape)
    ints = np.round(x / step + u - 0.5).astype(np.int64)
    return ints, u


def dequantize(ints: np.ndarray, dither: np.ndarray, step: float) -> np.ndarray:
    return (ints - dither + 0.5) * step


def predicted_retention(step: float, sigma: float = 1.0) -> float:
    """Closed form R_F = (1 + q^2 / 12 sigma^2)^-1 (Section 4.1)."""
    return 1.0 / (1.0 + step**2 / (12.0 * sigma**2))


class QuantizeRice(Codec):
    """fpack-style: step q = sigma / Q, dither seeded per mosaic (reproducible)."""

    family = "quantize"

    def __init__(self, Q: float, sigma: float = 1.0):
        self.Q = Q
        self.step = sigma / Q
        self.label = f"Q={Q:g}"

    def compress(self, mosaic: np.ndarray, seed: int) -> CodecResult:
        rng = np.random.default_rng(seed)
        ints, dither = quantize(mosaic, self.step, rng)
        return CodecResult(dequantize(ints, dither, self.step), rice_bits(ints))
