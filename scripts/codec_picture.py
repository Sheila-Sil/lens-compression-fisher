"""What each codec does to one lens.

Top row, one image: the subhalo signal plus the error the codec adds (the sky noise, common
to all panels, is removed), projected by P_perp and smoothed by one pixel.
Bottom row, mean of 2,048 images without a subhalo: the error that does not average away.
Usage: python scripts/codec_picture.py OUT TRAINED_WEIGHTS NEW_WEIGHTS NEW_LABEL LENS_INDEX
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lenscomp.codecs import linear
from lenscomp.codecs.base import run_codec
from lenscomp.codecs.jpeg2000 import JPEG2000
from lenscomp.detection import LensSetup
from lenscomp.experiment import measure, noise_draws
from lenscomp.population import random_lens

out, old, new, label, idx = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
B = 0.04  # a strong subhalo, so the picture is readable
inst, params, xy = random_lens(idx)
L = LensSetup(inst.name, inst=inst, params=params, sub_xy=xy)
noise = noise_draws(2048, 64, seed=99)
tpl = L.template(B)
perp = lambda e: (e.ravel() - L._q @ (L._q.T @ e.ravel())).reshape(64, 64)
codecs = [("JPEG-2000", JPEG2000(1.0)),
          ("Pixel-trained codec", linear.LinearCodec(linear.load_params(old), "old")),
          (label, linear.LinearCodec(linear.load_params(new), "new"))]
cols = [("Original", tpl.s_perp, np.zeros((64, 64)), None)]
for name, c in codecs:
    a, bpp = run_codec(c, L.mu0 + noise)
    b, _ = run_codec(c, L.image(B) + noise)
    m = measure(L, c, noise, b_values=(0.02,), n_boot=2)
    v = m.per_b["0.02"]
    cols.append((f"{name}\n{bpp:.2f} bpp", perp(b[0] - L.mu0 - noise[0]), perp((a - L.mu0 - noise).mean(0)), v))
    print(name, bpp, v["R_F"], v["beta"])

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 9})
fig, ax = plt.subplots(2, 5, figsize=(6.5, 2.95), layout="constrained")
ax[0, 0].imshow(L.image(B) + noise[0], cmap="gray", vmin=-3, vmax=0.8 * L.mu0.max())
ax[0, 0].set_title("The image", fontsize=9)
px = L.renderer.pixel_coords
iy, ix = np.unravel_index(np.argmin(np.hypot(px[0] - xy[0], px[1] - xy[1])), (64, 64))
ax[0, 0].add_patch(plt.Circle((ix, iy), 7, fill=False, color="#eb6834", lw=1.5))
ax[1, 0].axis("off")
ax[1, 0].text(0.5, 0.5, "Circle: a hidden clump\nof dark matter", ha="center", va="center", fontsize=8.5, color="#52514e",
              transform=ax[1, 0].transAxes)
v0 = np.abs(gaussian_filter(tpl.s_perp, 1)).max() * 0.6
for j, (name, sig, bias, v) in enumerate(cols, 1):
    ax[0, j].imshow(gaussian_filter(sig, 1), cmap="RdBu_r", vmin=-v0, vmax=v0)
    ax[1, j].imshow(gaussian_filter(bias, 0.7), cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax[0, j].set_title(name, fontsize=9)
    ax[1, j].set_xlabel("no false signal" if v is None else f"false signal {round(v['beta'], 2) + 0.0:+.2f}σ".replace("-", "−").replace("+0.00", "0.00"), fontsize=8.5)
    ax[0, j].set_xlabel("100% of evidence" if v is None else f"keeps {100 * v['R_F']:.0f}%", fontsize=8.5)
ax[0, 1].set_ylabel("With a clump", fontsize=9)
ax[1, 1].set_ylabel("No clump", fontsize=9)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color("#c3c2b7")
fig.savefig(out, dpi=300)
