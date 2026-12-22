"""Pilot figure: retention against rate, and lens-to-lens scatter of the null bias.

Reads pilot/ (python -m lenscomp pilot) and docs/jpeg2000_curve.json. The NC-sub and
NC-signal points are the paper's values as listed in README.md.
"""
import json
import sys

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lenscomp.population import load_population, summarise

BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

rows = json.load(open("pilot/euclid_bright/pilot.json"))
rd = lambda fam: sorted((m["bpp"], m["per_b"]["0.02"]["R_F"], m["per_b"]["0.02"]["R_F_err"]) for m in rows if m["family"] == fam)
j2k = json.load(open("docs/jpeg2000_curve.json"))
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), width_ratios=[1.25, 1], layout="constrained")
a.plot(*zip(*j2k), "-o", color=BLUE, lw=2, ms=5, label="JPEG-2000")
for fam, col, mk, name in (("linear", ORANGE, "s", "Learned, DCT start (pilot)"), ("dct", AQUA, "^", "Fixed DCT (pilot)")):
    x, y, e = zip(*rd(fam))
    a.errorbar(x, y, e, fmt="-" + mk, color=col, lw=2, ms=5, label=name)
a.plot([1.06, 1.47, 1.64], [0.299, 0.382, 0.396], "--D", color=MUTED, lw=1.5, ms=4.5, label="Learned, random start (paper)")
a.set(xlabel="Bit rate (bits per pixel)", ylabel="Retention $R_F$", xlim=(0.4, 3.1), ylim=(0, 1.0))
a.set_title("a. Signal kept: the ceiling is gone", loc="left", fontsize=10, fontweight="bold")
a.legend(frameon=False, fontsize=8, loc="lower right", handlelength=2, labelspacing=0.25, borderaxespad=0.1)
s = summarise(load_population("pilot/population"), min_snr=2.0)
g = lambda k: s[k]["beta_intrinsic_scatter"]
bars = [("NC-signal (paper)", 0.65, MUTED), ("NC-sub (paper)", 0.46, MUTED), ("DCT start, 0.9 bpp", g("linear λ=1"), ORANGE),
        ("DCT start, 1.35 bpp", g("linear λ=2"), ORANGE), ("JPEG-2000, 1.0 bpp", g("jpeg2000 1bpp"), BLUE),
        ("JPEG-2000, 1.5 bpp", g("jpeg2000 1.5bpp"), BLUE), ("Fixed DCT, 1.35 bpp", g("dct q=2.5σ"), AQUA)]
b.barh([x[0] for x in bars], [x[1] for x in bars], color=[x[2] for x in bars], height=0.62)
for i, x in enumerate(bars):
    b.text(x[1] + 0.012, i, f"{x[1]:.2f}", va="center", fontsize=8.5, color=INK)
b.invert_yaxis()
b.set(xlabel="Lens-to-lens scatter of β (σ)", xlim=(0, 0.76))
b.set_title("b. False signals: the open problem", loc="left", fontsize=10, fontweight="bold", x=-0.55)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(length=0)
a.grid(axis="y", color="#e1e0d9", lw=0.7); a.set_axisbelow(True)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "docs/pilot_figure.png", dpi=300)
