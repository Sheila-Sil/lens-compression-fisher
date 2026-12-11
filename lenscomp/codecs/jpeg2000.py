"""JPEG-2000 via Pillow/OpenJPEG: irreversible 9/7 wavelet, five decomposition
levels, rate control to a target bit rate (Section 3.3).

Images are mapped to 16-bit integers at sigma/64 per count before coding (adds
variance ~2e-5 sigma^2). The reported rate is the full codestream size.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, features

from .base import Codec, CodecResult

COUNTS_PER_SIGMA = 64
OFFSET = 8192  # keeps noise excursions and bright pixels inside [0, 65535]


def require_openjpeg():
    if not features.check("jpg_2000"):
        raise RuntimeError("Pillow was built without OpenJPEG; JPEG-2000 is unavailable")
    return features.version_codec("jpg_2000")


class JPEG2000(Codec):
    family = "jpeg2000"

    def __init__(self, target_bpp: float, levels: int = 5):
        require_openjpeg()
        self.target_bpp = target_bpp
        self.levels = levels
        self.label = f"{target_bpp:g}bpp"

    def compress(self, mosaic: np.ndarray, seed: int = 0) -> CodecResult:
        ints = np.round(mosaic * COUNTS_PER_SIGMA) + OFFSET
        if ints.min() < 0 or ints.max() > 65535:
            raise ValueError("image out of 16-bit range; adjust OFFSET")
        img = Image.fromarray(ints.astype(np.uint16))  # mode I;16
        buf = io.BytesIO()
        img.save(
            buf,
            format="JPEG2000",
            no_jp2=True,  # raw codestream
            irreversible=True,
            num_resolutions=self.levels + 1,
            quality_mode="rates",
            quality_layers=[16.0 / self.target_bpp],  # compression ratio for 16-bit input
        )
        nbytes = buf.tell()
        buf.seek(0)
        dec = np.asarray(Image.open(buf), dtype=np.float64)
        return CodecResult((dec - OFFSET) / COUNTS_PER_SIGMA, 8 * nbytes)
