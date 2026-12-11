"""Common codec interface and mosaicking.

Classical codecs compress 512 x 512 mosaics of 8 x 8 cutouts so headers are
negligible and rate control behaves as on a survey frame (Section 3.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TILES = 8


@dataclass
class CodecResult:
    decoded: np.ndarray
    bits: int


class Codec:
    family: str = ""
    label: str = ""
    per_cutout: bool = False  # True: compress_batch on (N, n, n) cutouts directly

    def compress(self, mosaic: np.ndarray, seed: int) -> CodecResult:  # pragma: no cover
        raise NotImplementedError


def to_mosaics(cutouts: np.ndarray, tiles: int = TILES) -> np.ndarray:
    """(N, n, n) -> (N / tiles^2, tiles*n, tiles*n)."""
    N, n, _ = cutouts.shape
    per = tiles * tiles
    if N % per:
        raise ValueError(f"number of cutouts must be a multiple of {per}")
    m = cutouts.reshape(N // per, tiles, tiles, n, n)
    return m.transpose(0, 1, 3, 2, 4).reshape(N // per, tiles * n, tiles * n)


def from_mosaics(mosaics: np.ndarray, n: int, tiles: int = TILES) -> np.ndarray:
    M = mosaics.shape[0]
    m = mosaics.reshape(M, tiles, n, tiles, n).transpose(0, 1, 3, 2, 4)
    return m.reshape(M * tiles * tiles, n, n)


def run_codec(codec: Codec, cutouts: np.ndarray, seed: int = 0):
    """Compress a stack of cutouts. Returns (decoded cutouts, bits per pixel)."""
    if codec.per_cutout:
        decoded, bits = codec.compress_batch(cutouts)
        return decoded, bits / cutouts.size
    n = cutouts.shape[-1]
    mosaics = to_mosaics(cutouts)
    out, bits = [], 0
    for i, m in enumerate(mosaics):
        r = codec.compress(m, seed=seed * 100003 + i)
        out.append(r.decoded)
        bits += r.bits
    return from_mosaics(np.stack(out), n), bits / cutouts.size
