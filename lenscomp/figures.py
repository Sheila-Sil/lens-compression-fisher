"""Figures 1-5 of the paper, from saved sweep and population results."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .analysis import curve  # noqa: E402

# Series colours (one per codec family; NC-smooth is drawn with open markers) and greys.
COLORS = {"jpeg2000": "#257de0", "quantize": "#f47230", "learned-sub": "#00b894", "learned-smooth": "#00b894",
          "learned-signal": "#8e44ad"}
LABELS = {"jpeg2000": "JPEG-2000", "quantize": "Quantize + Rice",
          "learned-sub": "Learned, NC-sub", "learned-smooth": "Learned, NC-smooth",
          "learned-signal": "Learned, NC-signal"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
FAMILIES = ("jpeg2000", "quantize", "learned-sub", "learned-smooth", "learned-signal")


def _style(ax, xlabel, ylabel, title, subtitle):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, fontweight="bold", pad=18)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=MUTED, fontsize=8.5)


def _series(ax, x, y, fam, yerr=None):
    open_marker = fam == "learned-smooth"
    ax.errorbar(x, y, yerr=yerr, color=COLORS[fam], lw=2, ls="--" if open_marker else "-",
                marker="o", ms=6, mfc="white" if open_marker else COLORS[fam], mec=COLORS[fam],
                mew=1.5, capsize=0, label=LABELS[fam], zorder=3)


def fig1(results, config="euclid_bright", b=0.02, out="figures/fig1_rate_distortion.png"):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    r = np.geomspace(0.08, 8, 200)
    ax.plot(r, 1 - 2.0 ** (-2 * r), color=MUTED, ls=":", lw=1.5, zorder=1)
    ax.text(0.09, 0.72, "Gaussian test channel, 1 − 2^(−2r)", color=MUTED, fontsize=8.5)
    for fam in FAMILIES:
        bpp, rf, err, *_ = curve(results, config, fam, b)
        if len(bpp):
            _series(ax, bpp, rf, fam, err)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    _style(ax, "Bit rate (bits per pixel, log scale)", "Retention R_F",
           "Fisher information on subhalo mass retained after compression",
           f"{config}, b = {b:g}″ · bootstrap ±1σ errors")
    return _save(fig, out)


def fig2(results, config="euclid_bright", b=0.02, out="figures/fig2_pixel_vs_science.png"):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    m = np.linspace(0, 2.7, 200)
    ax.plot(m, 1 / (1 + m), color=MUTED, ls=":", lw=1.5, zorder=1)
    ax.text(1.75, 0.40, "white noise: 1/(1 + MSE)", color=MUTED, fontsize=8.5)
    for fam in FAMILIES:
        bpp, rf, err, _, _, mse = curve(results, config, fam, b)
        if len(bpp):
            open_marker = fam == "learned-smooth"
            ax.scatter(mse, rf, s=40, color="white" if open_marker else COLORS[fam], edgecolor=COLORS[fam],
                       lw=1.5, label=LABELS[fam], zorder=3)
    ax.set_xlim(0, None)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    _style(ax, "Pixel MSE against the uncompressed input (σ²)", "Retention R_F",
           "Retention vs. pixel error", f"{config}, b = {b:g}″ · curve: retention if the error were white noise")
    return _save(fig, out)


def fig3(setup, codecs, b=0.04, seed=3, out="figures/fig3_images.png"):
    """codecs: list of (title, Codec). One noisy realisation through each codec."""
    from .codecs.base import run_codec

    truth = setup.image(b)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((64, *truth.shape))  # 64 cutouts = one mosaic for classical codecs
    data = truth + noise
    tpl = setup.template(b)
    ncol = len(codecs) + 2
    fig, axes = plt.subplots(2, ncol, figsize=(2 * ncol, 4.3))
    vmax = np.percentile(data[0], 99.5)
    axes[0, 0].imshow(data[0], cmap="magma", vmin=0, vmax=vmax)
    axes[0, 0].set_title("input (uncompressed)", fontsize=8)
    axes[1, 0].imshow(truth, cmap="magma", vmin=0, vmax=vmax)
    axes[1, 0].set_title("noise-free truth", fontsize=8)
    for j, (title, codec) in enumerate(codecs, start=1):
        dec, bpp = run_codec(codec, data, seed=seed)
        axes[0, j].imshow(dec[0], cmap="magma", vmin=0, vmax=vmax)
        axes[0, j].set_title(f"{title}\n{bpp:.2f} bpp", fontsize=8)
        axes[1, j].imshow(dec[0] - data[0], cmap="RdBu_r", vmin=-3, vmax=3)
        axes[1, j].set_title("decoded − input (±3σ)", fontsize=8)
    lim = np.abs(tpl.s).max()
    axes[0, -1].imshow(tpl.s, cmap="RdBu_r", vmin=-lim, vmax=lim)
    axes[0, -1].set_title(f"subhalo signal s\n({tpl.mass:.1e} M☉)", fontsize=8)
    axes[1, -1].imshow(tpl.s_perp, cmap="RdBu_r", vmin=-lim, vmax=lim)
    axes[1, -1].set_title("marginalised s⊥", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(h_pad=1.5)
    return _save(fig, out)


def fig4(results, config="euclid_bright", b=0.02, out="figures/fig4_null_bias.png"):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.axhline(0, color=MUTED, lw=0.8)
    for fam in FAMILIES:
        bpp, _, _, beta, berr, _ = curve(results, config, fam, b)
        if len(bpp):
            _series(ax, bpp, beta, fam, berr)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.legend(frameon=False, loc="best", fontsize=8.5)
    _style(ax, "Bit rate (bits per pixel, log scale)", "Null bias β (σ)",
           "Mean detection statistic in subhalo-free images after compression",
           f"{config}, template b = {b:g}″ · relative to raw data with the same noise")
    return _save(fig, out)



def fig5(lenses, b=0.02, min_snr=2.0, out="figures/fig5_population_bias.png"):
    """Null bias beta of every population lens, per codec setting (one row each)."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    meas0 = lenses[0]["measurements"]
    keep = [L for L in lenses if L["measurements"][0]["per_b"][f"{b:g}"]["snr_raw"] >= min_snr]
    rng = np.random.default_rng(0)
    for j, m0 in enumerate(meas0):
        y = len(meas0) - 1 - j
        beta = np.array([L["measurements"][j]["per_b"][f"{b:g}"]["beta"] for L in keep])
        err = np.array([L["measurements"][j]["per_b"][f"{b:g}"]["beta_err"] for L in keep])
        jitter = rng.uniform(-0.18, 0.18, len(beta))
        col = COLORS.get(m0["family"], MUTED)
        ax.errorbar(beta, y + jitter, xerr=err, fmt="o", ms=4, color=col, alpha=0.75, elinewidth=0.8, capsize=0)
        ax.plot([beta.mean()] * 2, [y - 0.32, y + 0.32], color=TEXT, lw=2)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(meas0)))
    ax.set_yticklabels([f"{LABELS.get(m['family'], m['family'])}, {m['label']}" for m in meas0][::-1], fontsize=8.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_xlabel("Null bias β (σ)", color=MUTED)
    ax.set_title("Null bias over a population of lenses", loc="left", color=TEXT, fontsize=11,
                 fontweight="bold", pad=18)
    ax.text(0, 1.015, f"{len(keep)} random Euclid-like lenses, template b = {b:g}″ · bar: population mean · "
            "±1σ per lens", transform=ax.transAxes, color=MUTED, fontsize=8.5)
    return _save(fig, out)


def _save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out
