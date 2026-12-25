"""Figures for the #865 report, drawn only from the saved results.

    python scripts/issue_865/plot_figures.py --work <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from common import CLASSES, IG_GROUPS, MODELS, RESULTS, SUBS, signal_map

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c8c8c8", "text.color": INK, "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": INK, "axes.titlesize": 10,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 160})


def dots(ax, y, stat, color, label=None):
    """Seed values as open dots, the mean filled, the group interval as a line."""
    ax.plot(stat["group_ci95"], [y, y], color=color, lw=2, solid_capstyle="round")
    if "per_seed" in stat:
        ax.plot(stat["per_seed"], np.full(5, y + 0.2), "o", ms=4, mfc="white", mec=color)
    ax.plot(stat["mean"], y, "o", ms=8, color=color, mec="white", mew=1.5, label=label)


def counterfactual(s, out):
    names = {"ring_growth": "Bigger ring, no substructure",
             "local_nominal": "Add substructure, ring size fixed",
             "local_ring_matched": "Add substructure, ring matched to no_sub"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), sharex=True, sharey=True)
    for ax, c in zip(axes, SUBS):
        for y, (k, color) in enumerate(zip(names, (ORANGE, BLUE, AQUA))):
            dots(ax, -y, s["counterfactuals"]["trained"][c]["margin"][k], color)
        ax.axvline(0, color="#c8c8c8", lw=1, zorder=0)
        ax.set(title=c, xlabel=f"Change in logit margin, z({c}) − z(no_sub)")
        ax.set_yticks([0, -1, -2], names.values())
        ax.set_ylim(-2.5, 0.6)
    save(fig, out / "counterfactual_margins.png")


def metric(s, radial, out):
    att = s["attribution"]["contrast"]
    names = {"trained": "Trained CNNs", "random": "Randomised CNNs",
             "radial_baseline": "Ridge (radial only)", "angular_template": "Template (angular only)"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    light = radial["no_sub_counts_vs_source_light"]["0.25"]
    for ax, key, title in ((axes[0], "ig_over_input_0.25", "Existing metric: ig_over_input, ±0.25″"),
                           (axes[1], "radial_enrichment_f50", "On the footprint: radial_enrichment")):
        for i, c in enumerate(SUBS):
            for y, m in enumerate(names):
                dots(ax, -y - 0.35 * i, att[c]["ring_matched"][m][key], (BLUE, ORANGE)[i],
                     c if y == 0 else None)
        ax.axvline(1, color="#c8c8c8", lw=1, zorder=0)
        ax.set(title=title, xlabel="Ratio (1 = null)")
    axes[1].set_xlim(0, 3.5)
    light = light["source_light_ig_over_input"]
    ratio = [light[f"{c}_ring_matched"] for c in SUBS]
    for v, color in zip(ratio, (BLUE, ORANGE)):
        axes[0].axvline(v, color=color, lw=1, ls="--", zorder=0)
    axes[0].text(max(ratio), -2.2, " source light\n alone", color="#666666", fontsize=8, va="center")
    axes[0].set_yticks([-y - 0.17 for y in range(4)], names.values())
    axes[1].legend(loc="upper right")
    save(fig, out / "metric_comparison.png")


def example(work, out, group=50, seed=0):
    z = np.load(work / "renders.npz")
    ig = np.load(work / f"ig_trained_seed{seed}.npz")
    col = {(str(i), int(t)): n for n, (i, t) in enumerate(zip(ig["images"], ig["targets"]))}
    n = IG_GROUPS.index(group)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.1))
    masks = np.load(work / "footprints.npz")
    for row, c in zip(axes, SUBS):
        i = MODELS.index(f"{c}_ring_matched")
        _, s = signal_map(z["models"][group, i], z["models"][group, 0], z["exposure"][group])
        t = CLASSES.index(c)
        maps = [ig["maps"][n, col[im, t]] - ig["maps"][n, col[im, 0]]
                for im in (f"{c}_ring_matched", "no_sub")]
        top = np.quantile(np.abs(maps[0]), 0.998)
        f = masks[f"ring_matched_{c}_masks"][group, 0]
        panels = [(np.sqrt(z["counts"][group, i, 0]), "gray", None, "Ring-matched image (√counts)"),
                  (s, "RdBu_r", np.abs(s).max(), "Substructure signal S"),
                  (maps[0], "RdBu_r", top, f"IG contrast, CNN seed {seed}"),
                  (maps[1], "RdBu_r", top, "Same IG, paired no_sub image")]
        for ax, (im, cmap, lim, title) in zip(row, panels):
            ax.imshow(im[25:125, 25:125], cmap=cmap, origin="lower",
                      **({} if lim is None else {"vmin": -lim, "vmax": lim}))
            if cmap != "gray":
                ax.contour(f[25:125, 25:125], [0.5], colors=INK, linewidths=0.6)
            ax.set(xticks=[], yticks=[], title=title)
        row[0].set_ylabel(c)
    save(fig, out / "example_group050.png")


def deletion(out):
    d = json.loads((RESULTS / "deletion_insertion_curves.json").read_text())
    styles = {"ig_abs": (BLUE, "-", "|IG|"), "brightness": (ORANGE, "-", "Raw brightness"),
              "random_model_ig": (AQUA, "-", "Randomised CNN |IG|"), "random": (GREY, "--", "Random")}
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.9), sharey=True)
    for ax, name in zip(axes, ("no_sub", "cdm_nominal", "axion_nominal")):
        for r, (color, ls, label) in styles.items():
            ax.plot(d["fraction"], d["curves"][f"{name}|{r}"]["deletion"], color=color, ls=ls,
                    lw=2, label=label)
        ax.set(title=name, xlabel="Fraction of non-zero pixels deleted", ylim=(0, 1))
    axes[0].set_ylabel("True-class probability")
    axes[-1].legend(fontsize=8)
    save(fig, out / "deletion_curves.png")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    out = RESULTS / "figures"
    out.mkdir(exist_ok=True)
    s = json.loads((RESULTS / "summary.json").read_text())
    counterfactual(s, out)
    metric(s, json.loads((RESULTS / "radial_baseline_summary.json").read_text()), out)
    example(a.work, out)
    deletion(out)


if __name__ == "__main__":
    main()
