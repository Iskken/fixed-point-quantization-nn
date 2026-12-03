"""
Two figures for the methods section: how each method passes through rounding.

  rounding_forward:   the quantizer's output in the training forward pass
                      (STE, EWGS and DSQ round; the staircase computes S; DSQ's soft curve shown dashed, since it is
                      used only for the gradient)
  rounding_backward:  the factor each method multiplies the incoming gradient by (d output / d input)

Drawn on the shared grid x = (L - 1) x_n with 2 bits (levels 0..3), so one grid step is 1. The curves use the same
formulas as quantizers/piecewise.py (stair_geometry), quantizers/dsq.py (soft_quantize, dsq_slopes) and
quantizers/ewgs.py (Eq. 4), re-written in numpy so the script needs only matplotlib; check_against_modules()
compares them with the modules when torch is available.

    python piecewise_nonlinearity/plot_rounding.py      # e.g. ~/miniconda3/envs/quant/bin/python

Writes PNG and PDF files to piecewise_nonlinearity/figures/ (git-ignored).
"""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")

LEVELS = 4  # 2 bits: levels 0, 1, 2, 3 on the grid
ALPHA, BETA = 3.0, 2.0  # the staircase at the end of its ramp, the tuned 4/4 shape (selection_piecewise_w4a4.json)
DSQ_ALPHA = 0.2  # DSQ's starting alpha (paper 4.2.3) and its tuned setting at 4/4
EWGS_DELTA = 1.5  # illustrative only: the tuned delta (1e-4 to 1e-3) changes the gradient by less than 0.1 %

# fixed categorical order; checked for colour-vision deficiency (min OKLab dE 9.2) and normal vision (min 18.4)
C_STE, C_EWGS, C_DSQ, C_STAIR = "#2a78d6", "#eb6834", "#1baf7a", "#c2307a"
INK, MUTED, GRID = "#14171c", "#59616d", "#dde1e7"

plt.rcParams.update({
    "font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def stair_geometry(alpha, beta):
    """As quantizers/piecewise.stair_geometry: flat width a, flat slope s1, steep slope s2 (grid step 1)."""
    a = alpha / (alpha + 1.0)
    b = 1.0 / (alpha + 1.0)
    c = 1.0 / (1.0 + beta * alpha)
    return a, c / a, (1.0 - c) / b


def staircase(x, alpha, beta):
    """S on the grid and its slope (the exact backward)."""
    a, s1, s2 = stair_geometry(alpha, beta)
    centers = np.round(x)
    diff = x - centers
    flat = np.abs(diff) <= a / 2.0
    steep = np.sign(diff) * (a / 2.0 * s1 + (np.abs(diff) - a / 2.0) * s2)
    return centers + np.where(flat, diff * s1, steep), np.where(flat, s1, s2)


def dsq(x, alpha, levels=LEVELS):
    """DSQ's soft curve on the grid (quantizers/dsq.soft_quantize times L - 1) and its slope."""
    i = np.clip(np.floor(x), None, levels - 2)
    k = np.log(2.0 / alpha - 1.0)
    s = 1.0 / (1.0 - alpha)
    t = x - i - 0.5
    phi = s * np.tanh(k * t)
    return i + (phi + 1.0) / 2.0, 0.5 * s * k / np.cosh(k * t) ** 2


def ewgs_factor(x, delta, sign_g, levels=LEVELS):
    """EWGS Eq. 4, 1 + delta sign(g) (x_n - x_q), with x_n - x_q = (x - round(x)) / (L - 1) on the grid."""
    return 1.0 + delta * sign_g * (x - np.round(x)) / (levels - 1)


def with_breaks(x, y, jump=0.05):
    """Insert a NaN wherever y jumps between two neighbouring samples, so no vertical riser is drawn at a
    discontinuity (the continuous curves change by far less than `jump` per sample)."""
    cut = np.nonzero(np.abs(np.diff(y)) > jump)[0] + 1
    return np.insert(x.astype(float), cut, np.nan), np.insert(y.astype(float), cut, np.nan)


def grid_axes(ax):
    ax.set_xlim(-0.05, LEVELS - 1 + 0.05)
    ax.set_xticks(range(LEVELS))
    for m in np.arange(0.5, LEVELS - 1, 1.0):  # rounding thresholds, midway between levels
        ax.axvline(m, color=GRID, lw=0.8, ls=(0, (2, 3)), zorder=0)
    ax.set_xlabel("input on the grid, (L − 1)·xₙ   (2 bits: levels 0–3)")


def plot_forward(ax):
    x = np.linspace(0, LEVELS - 1, 3000)
    ax.plot(x, x, color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1, label="identity (no quantization)")
    xr, yr = with_breaks(x, np.round(x))
    ax.plot(xr, yr, color=C_STE, lw=2.0, zorder=3, solid_capstyle="round",
            label="rounding: forward of STE, EWGS and DSQ")
    soft, _ = dsq(x, DSQ_ALPHA)  # continuous: phi = s tanh(K / 2) = 1 at the levels
    ax.plot(x, soft, color=C_DSQ, lw=1.4, ls=(0, (4, 2)), zorder=2,
            label=f"DSQ soft curve (α = {DSQ_ALPHA:g}): used only for the gradient")
    s, _ = staircase(x, ALPHA, BETA)
    ax.plot(x, s, color=C_STAIR, lw=2.0, zorder=4, solid_capstyle="round",
            label=f"staircase S (α = {ALPHA:g}, β = {BETA:g}): training forward")
    ax.set_ylim(-0.1, LEVELS - 1 + 0.1)
    ax.set_yticks(range(LEVELS))
    ax.set_ylabel("output on the grid")
    ax.set_title("Forward pass: what the network computes during training", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper left", fontsize=8.5, handlelength=2.6, labelcolor=INK)
    grid_axes(ax)


def plot_backward(ax):
    x = np.linspace(0, LEVELS - 1, 3000)
    a, s1, s2 = stair_geometry(ALPHA, BETA)
    ax.plot(x, np.ones_like(x), color=C_STE, lw=2.0, zorder=3,
            label="STE: 1 everywhere (also the staircase's slope-1 ablation)")
    for sign, ls, name in ((1, "-", "g > 0"), (-1, (0, (4, 2)), "g < 0")):
        xe, ye = with_breaks(x, ewgs_factor(x, EWGS_DELTA, sign))
        ax.plot(xe, ye, color=C_EWGS, lw=1.5, ls=ls, zorder=4,
                label=f"EWGS, incoming gradient {name} (δ = {EWGS_DELTA:g}, exaggerated)")
    _, slope_d = dsq(x, DSQ_ALPHA)
    ax.plot(x, slope_d, color=C_DSQ, lw=1.8, zorder=3, label=f"DSQ: slope of its soft curve (α = {DSQ_ALPHA:g})")
    _, slope_s = staircase(x, ALPHA, BETA)
    xs, ys = with_breaks(x, slope_s)
    ax.plot(xs, ys, color=C_STAIR, lw=2.0, zorder=5, label=f"staircase, exact backward: slopes of S (α = {ALPHA:g}, β = {BETA:g})")
    ax.annotate(f"s₂ = {s2:.2f}", (1.5, s2), xytext=(0, 4), textcoords="offset points", ha="center",
                va="bottom", fontsize=8.5, color=INK)
    ax.annotate(f"s₁ = {s1:.2f}", (1.0, s1), xytext=(0, -5), textcoords="offset points", ha="center",
                va="top", fontsize=8.5, color=INK)
    _, d_level = dsq(np.array([1.0]), DSQ_ALPHA)
    _, d_mid = dsq(np.array([1.5]), DSQ_ALPHA)
    ax.annotate(f"{d_mid[0]:.2f}", (2.5, d_mid[0]), xytext=(6, 2), textcoords="offset points", ha="left",
                va="bottom", fontsize=8.5, color=INK)
    ax.annotate(f"{d_level[0]:.2f}", (2.0, d_level[0]), xytext=(0, -5), textcoords="offset points",
                ha="center", va="top", fontsize=8.5, color=INK)
    ax.set_ylim(-0.25, 3.9)
    ax.set_ylabel("factor on the incoming gradient, ∂output/∂input")
    ax.set_title("Backward pass: how each method scales the gradient", loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.5, handlelength=2.6, labelcolor=INK,
              ncol=1)
    grid_axes(ax)


def check_against_modules():
    """Compare the numpy curves with the training code (needs torch); silently skipped without it."""
    try:
        import torch
        from piecewise_nonlinearity.quantizers import dsq as dsq_lib
        from piecewise_nonlinearity.quantizers import piecewise as pw
    except ImportError:
        return
    x = np.linspace(0, LEVELS - 1, 301)
    xt = torch.tensor(x / (LEVELS - 1), dtype=torch.float64, requires_grad=True)
    out = pw._Staircase.apply(xt, LEVELS, ALPHA, BETA, True)
    out.sum().backward()
    assert np.allclose(out.detach().numpy() * (LEVELS - 1), staircase(x, ALPHA, BETA)[0], atol=1e-9)
    soft = dsq_lib.soft_quantize(torch.tensor(x / (LEVELS - 1)), LEVELS, torch.tensor(DSQ_ALPHA, dtype=torch.float64))
    assert np.allclose(soft.numpy() * (LEVELS - 1), dsq(x, DSQ_ALPHA)[0], atol=1e-9)
    mid, level = dsq_lib.dsq_slopes(DSQ_ALPHA)
    assert np.isclose(dsq(np.array([1.5]), DSQ_ALPHA)[1][0], mid) and np.isclose(dsq(np.array([1.0]), DSQ_ALPHA)[1][0], level)
    print("curves match the training code")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)


def main():
    check_against_modules()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    plot_forward(ax)
    save(fig, "rounding_forward")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    plot_backward(ax)
    save(fig, "rounding_backward")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    plot_forward(a)
    plot_backward(b)
    fig.tight_layout(w_pad=3)
    save(fig, "rounding_forward_backward")
    print("written to", OUT)


if __name__ == "__main__":
    main()
