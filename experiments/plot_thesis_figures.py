"""
Redraw Figures 4.1, 4.2, 5.2 and 5.3 of the post-training quantization thesis
in the same style as its Figures 4.3 and 5.1: no titles, a serif font that
matches the text, direct labels, and one color per entity.

    python -m experiments.plot_thesis_figures             # draw from saved data
    python -m experiments.plot_thesis_figures --capture   # rerun 4.1 and 4.2 first

Figures 5.2 and 5.3 read the 24-seed summary written by
experiments/PTQ_techniques_on_complex_model/run_multiseed_ptq_comparison.py.

Figures 4.1 and 4.2 come from early NumPy scripts that displayed their plots
without saving any data. With --capture, both scripts are rerun unchanged
apart from the setting noted below, and the values they plot are recorded in
results/thesis_figures/*.json:

  * Figure 4.1: experiments/run_egv_distribution.py as of commit 632a8be (later
    commits changed its settings). That script does not seed its first draw
    of eigenvalues (dimension 3, condition number 2), so this one point varies
    slightly from run to run; every other point is reproducible.
  * Figure 4.2: experiments/run_quantized_mlp_experiment.py with 8 instead of
    16 total bits, as in the thesis.

The figures are written to results/thesis_figures/ under the file names the
thesis uses (cond_sensitivity.png, sine_quantized.png, mlp_paired_scatter.png,
mlp_lr_sensitivity.png).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results", "thesis_figures")
MULTISEED_SUMMARY = os.path.join(
    REPO_ROOT, "results", "PTQ_techniques_on_complex_model", "multiseed_summary.json")
COND_DATA = os.path.join(OUT_DIR, "cond_sensitivity_data.json")
SINE_DATA = os.path.join(OUT_DIR, "sine_quantized_data.json")

COND_COMMIT = "632a8be"  # version of run_egv_distribution.py behind Figure 4.1

# ----------------------------------------------------------------------------
# Style (Okabe-Ito colors, as in Figures 4.3 and 5.1)
# ----------------------------------------------------------------------------
BLUE = "#0072B2"         # quantized activations / quantized network
VERMILLION = "#D55E00"   # floating-point activations
INK = "#333333"          # axes, float model
MUTED = "#656565"        # reference lines and notes
LIGHT = "#b5b5b5"        # data points in the background
GRID = "#e6e6e6"
# One hue from light to dark for the ordered input dimensions of Figure 4.1
DIM_RAMP = ["#6aaed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]


def apply_thesis_style():
    plt.rcParams.update({
        "font.family": "serif",
        # The first font found is used; cmr10 (Computer Modern) ships with matplotlib.
        "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,   # proper minus signs and powers of ten
        "axes.unicode_minus": True,
        "font.size": 9,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "lines.markeredgecolor": "white",
        "lines.markeredgewidth": 1.0,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, REPO_ROOT)}")


# ----------------------------------------------------------------------------
# Data capture for the two early NumPy experiments (--capture)
# ----------------------------------------------------------------------------
# Runs a script with matplotlib's plotting calls replaced by recorders, so the
# experiment itself runs unchanged and only what it would have drawn is kept.
_RECORDER = r"""
import json, os, runpy, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

calls = []
def _arr(v):
    import numpy as np
    return np.asarray(v, dtype=float).ravel().tolist()
def _errorbar(x, y, yerr=None, **kw):
    calls.append({"kind": "errorbar", "x": _arr(x), "y": _arr(y),
                  "yerr": _arr(yerr) if yerr is not None else None, "label": kw.get("label")})
def _plot(*args, **kw):
    if len(args) >= 2:
        calls.append({"kind": "plot", "x": _arr(args[0]), "y": _arr(args[1]), "label": kw.get("label")})
def _scatter(x, y, *args, **kw):
    calls.append({"kind": "scatter", "x": _arr(x), "y": _arr(y), "label": kw.get("label")})
plt.errorbar, plt.plot, plt.scatter = _errorbar, _plot, _scatter
plt.show = lambda *a, **k: None

script, out, replace_from, replace_to = sys.argv[1:5]
sys.path.insert(0, os.getcwd())
source = open(script).read()
if replace_from:
    assert source.count(replace_from) == 1, replace_from
    source = source.replace(replace_from, replace_to)
namespace = {"__name__": "__main__", "__file__": script}
exec(compile(source, script, "exec"), namespace)
extra = {k: float(namespace[k]) for k in ("float_mse",) if k in namespace}
if "results" in namespace and isinstance(namespace["results"], list):
    extra["results"] = [{k: (float(v) if not hasattr(v, "tolist") else v.tolist())
                         for k, v in r.items() if k in ("fractional_bits", "quant_mse", "cond",
                                                        "set_size", "baseline_mse", "quantized_mse")}
                        for r in namespace["results"]]
json.dump({"calls": calls, **extra}, open(out, "w"), indent=1)
"""


def _run_recorded(script, out, cwd, replace_from="", replace_to=""):
    subprocess.run([sys.executable, "-c", _RECORDER, script, out, replace_from, replace_to],
                   cwd=cwd, check=True)


def capture_cond_sensitivity():
    """Rerun run_egv_distribution.py as of commit 632a8be (Figure 4.1)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tree = os.path.join(tmp, "tree")
        subprocess.run(["git", "worktree", "add", "--detach", tree, COND_COMMIT],
                       cwd=REPO_ROOT, check=True)
        try:
            raw = os.path.join(tmp, "raw.json")
            _run_recorded("experiments/run_egv_distribution.py", raw, cwd=tree)
            recorded = json.load(open(raw))
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", tree], cwd=REPO_ROOT, check=True)
    series = [{"dimension": int(c["label"].split("=")[1]), "condition_number": c["x"],
               "mean_ratio": c["y"], "std_ratio": c["yerr"]}
              for c in recorded["calls"] if c["kind"] == "errorbar"]
    json.dump({
        "source": f"experiments/run_egv_distribution.py at commit {COND_COMMIT}, rerun unchanged",
        "quantity": "test MSE with weights in 8/4 divided by floating-point test MSE; "
                    "mean and standard deviation over five eigenvalue draws",
        "note": "the eigenvalue draws of the first point (dimension 3, condition number 2) "
                "are not seeded in that script",
        "series": series,
        "runs": recorded.get("results", []),
    }, open(COND_DATA, "w"), indent=1)
    print(f"wrote {os.path.relpath(COND_DATA, REPO_ROOT)}")


def capture_sine_quantized():
    """Rerun run_quantized_mlp_experiment.py with 8 total bits (Figure 4.2)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "raw.json")
        _run_recorded("experiments/run_quantized_mlp_experiment.py", raw, cwd=REPO_ROOT,
                      replace_from="total_bits=16", replace_to="total_bits=8")
        recorded = json.load(open(raw))
    calls = {c["label"]: c for c in recorded["calls"] if c.get("label")}
    quantized = {int(label.split("=")[1]): c["y"] for label, c in calls.items()
                 if label.startswith("Q fb=")}
    json.dump({
        "source": "experiments/run_quantized_mlp_experiment.py rerun with total_bits=8",
        "total_bits": 8,
        "x": calls["Float Model"]["x"],
        "y_test": calls["Ground Truth"]["y"],
        "y_float": calls["Float Model"]["y"],
        "y_quantized": {str(k): v for k, v in sorted(quantized.items())},
        "float_test_mse": recorded.get("float_mse"),
        "quantized_test_mse": {str(int(r["fractional_bits"])): r["quant_mse"]
                               for r in recorded.get("results", [])},
    }, open(SINE_DATA, "w"), indent=1)
    print(f"wrote {os.path.relpath(SINE_DATA, REPO_ROOT)}")


# ----------------------------------------------------------------------------
# Figure 4.1: quantization error ratio against the condition number
# ----------------------------------------------------------------------------
def plot_cond_sensitivity():
    data = json.load(open(COND_DATA))
    series = sorted(data["series"], key=lambda s: s["dimension"])
    fig, ax = plt.subplots(figsize=(5.0, 3.25))
    for color, s in zip(DIM_RAMP, series):
        ax.errorbar(s["condition_number"], s["mean_ratio"], yerr=s["std_ratio"],
                    color=color, marker="o", capsize=2, elinewidth=0.9, capthick=0.9,
                    label=f"{s['dimension']}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    kappas = series[0]["condition_number"]
    ax.xaxis.set_major_locator(FixedLocator(kappas))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{k:g}" for k in kappas])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(kappas[0] / 1.5, kappas[-1] * 1.5)
    ax.set_xlabel(r"Condition number $\kappa$")
    ax.set_ylabel("Quantized / floating-point test MSE")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([h[0] for h in handles], labels, title="Input dimension", loc="upper left",
              handlelength=1.6, title_fontsize=9, borderaxespad=0.2)
    _save(fig, "cond_sensitivity.png")


# ----------------------------------------------------------------------------
# Figure 4.2: the sine network, floating point and quantized
# ----------------------------------------------------------------------------
def plot_sine_quantized():
    data = json.load(open(SINE_DATA))
    x = np.array(data["x"])
    bits = data["total_bits"]
    fig, axes = plt.subplots(2, 2, figsize=(4.6, 3.3), sharex=True, sharey=True)
    for ax, (fb, yq) in zip(axes.flat, sorted(data["y_quantized"].items(), key=lambda kv: int(kv[0]))):
        fb = int(fb)
        ax.scatter(x, data["y_test"], s=3, color=LIGHT, linewidths=0, zorder=1,
                   label="test data")
        ax.plot(x, data["y_float"], color=INK, linewidth=1.0, linestyle=(0, (4, 2)), zorder=2,
                label="floating point")
        ax.plot(x, yq, color=BLUE, linewidth=1.6, zorder=3, label="quantized")
        limit = 2.0 ** (bits - fb - 1)
        ax.text(0.03, 0.96, f"{bits}/{fb}", transform=ax.transAxes, ha="left", va="top",
                fontsize=10)
        ax.text(0.03, 0.80, rf"range $\pm{limit:g}$", transform=ax.transAxes, ha="left",
                va="top", fontsize=8, color=MUTED)
        ax.grid(axis="y")
    for ax in axes[1]:
        ax.set_xlabel("$x$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$y$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.995),
               markerscale=3, handlelength=2.0, columnspacing=1.6)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    _save(fig, "sine_quantized.png")


# ----------------------------------------------------------------------------
# Figure 5.2: paired comparison of the two fine-tuning strategies
# ----------------------------------------------------------------------------
def plot_paired_scatter():
    summary = json.load(open(MULTISEED_SUMMARY))
    a = summary["protocol_a_val_selected"]
    fa = np.array(a["float_acts_test_mse"])   # fine-tuned on floating-point activations
    qa = np.array(a["quant_acts_test_mse"])   # fine-tuned on quantized activations
    n = len(fa)
    wins = int((qa < fa).sum())
    p = stats.ttest_rel(fa, qa).pvalue

    lo, hi = 0.15, 0.20
    fig, ax = plt.subplots(figsize=(3.8, 3.65))
    ax.fill_between([lo, hi], [lo, lo], [lo, hi], color=BLUE, alpha=0.06, linewidth=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    better_q = qa < fa
    ax.scatter(fa[better_q], qa[better_q], s=30, color=BLUE, edgecolors="white",
               linewidths=0.8, zorder=3)
    ax.scatter(fa[~better_q], qa[~better_q], s=30, color=VERMILLION, edgecolors="white",
               linewidths=0.8, zorder=3)
    ax.text(0.97, 0.03, f"quantized\nactivations better\n{wins} of {n} seeds",
            transform=ax.transAxes, ha="right", va="bottom", color=BLUE, fontsize=9)
    ax.text(0.03, 0.97, f"floating-point activations better\n{n - wins} of {n} seeds",
            transform=ax.transAxes, ha="left", va="top", color=VERMILLION, fontsize=9)
    ax.text(0.03, 0.80, f"paired $t$-test: $p = {p:.4f}$", transform=ax.transAxes,
            ha="left", va="top", color=MUTED, fontsize=8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ticks = [0.15, 0.16, 0.17, 0.18, 0.19, 0.20]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.grid(axis="both")
    ax.set_xlabel("Test MSE, fine-tuned on\nfloating-point activations")
    ax.set_ylabel("Test MSE, fine-tuned on\nquantized activations")
    _save(fig, "mlp_paired_scatter.png")


# ----------------------------------------------------------------------------
# Figure 5.3: both strategies at each fixed learning rate
# ----------------------------------------------------------------------------
def plot_lr_sensitivity():
    summary = json.load(open(MULTISEED_SUMMARY))
    per_lr = summary["protocol_b_fixed_lr"]
    # learning rates at which fine-tuning diverged (test MSE above 1) are left out
    stable = sorted((float(lr) for lr, v in per_lr.items()
                     if max(max(v["float_acts"]), max(v["quant_acts"])) < 1.0))
    variants = [("float_acts", VERMILLION, "floating-point\nactivations"),
                ("quant_acts", BLUE, "quantized\nactivations")]

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for key, color, label in variants:
        vals = [np.array(per_lr[f"{lr:g}"][key]) for lr in stable]
        means = np.array([v.mean() for v in vals])
        sems = np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in vals])
        ax.errorbar(stable, means, yerr=sems, color=color, marker="o", capsize=2.5,
                    elinewidth=0.9, capthick=0.9, zorder=3)
        ax.annotate(label, (stable[-1], means[-1]), xytext=(9, 0), textcoords="offset points",
                    ha="left", va="center", color=color, fontsize=9, linespacing=1.0)

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(stable))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{lr:g}" for lr in stable])
    ax.set_xlim(stable[0] / 1.6, stable[-1] * 1.6)
    y0, y1 = ax.get_ylim()
    span = y1 - y0
    ax.set_ylim(y0 - 0.42 * span, y1)
    ax.yaxis.set_major_locator(FixedLocator([t for t in ax.get_yticks() if t >= y0]))

    # seeds on which quantized activations win, and the paired t-test, per rate
    row_win, row_p = y0 - 0.17 * span, y0 - 0.34 * span
    for lr in stable:
        f = np.array(per_lr[f"{lr:g}"]["float_acts"])
        q = np.array(per_lr[f"{lr:g}"]["quant_acts"])
        p = stats.ttest_rel(f, q).pvalue
        color = BLUE if p < 0.05 else MUTED
        ax.text(lr, row_win, f"{int((q < f).sum())}/{len(f)}", ha="center", va="center",
                color=color, fontsize=9)
        p_text = "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$" if p < 0.1 else f"$p = {p:.2f}$"
        ax.text(lr, row_p, p_text, ha="center", va="center", color=color, fontsize=8)
    ax.spines["left"].set_bounds(ax.get_yticks()[0], y1)
    ax.set_xlabel("Fine-tuning learning rate")
    ax.set_ylabel("Mean test MSE over 24 seeds")
    _save(fig, "mlp_lr_sensitivity.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--capture", action="store_true",
                        help="rerun the experiments behind Figures 4.1 and 4.2 and save their data")
    args = parser.parse_args()
    if args.capture or not os.path.exists(COND_DATA):
        capture_cond_sensitivity()
    if args.capture or not os.path.exists(SINE_DATA):
        capture_sine_quantized()
    apply_thesis_style()
    plot_cond_sensitivity()
    plot_sine_quantized()
    plot_paired_scatter()
    plot_lr_sensitivity()


if __name__ == "__main__":
    main()
