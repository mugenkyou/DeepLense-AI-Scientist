"""Figures for the Phase 3 report, drawn from the result files and renders.

    python issue_865_phase3/scripts/plot_phase3.py --renders <dir> --old-summary <json>
        --out issue_865_phase3/results --figures issue_865_phase3/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import angular_effect as ae
import numpy as np

from common import read_csv
from plot_figures import AQUA, BLUE, GREY, INK, ORANGE, dots, plt, save

XLABEL = "Change in margin, z(axion) − z(no_sub), logits"


def forest(ax, entries):
    for y, (_, stat, color) in enumerate(entries):
        dots(ax, -y, stat, color)
    ax.axvline(0, color="#c8c8c8", lw=1, zorder=0)
    ax.set_yticks(-np.arange(len(entries)), [e[0] for e in entries])
    ax.set_ylim(-len(entries) + 0.5, 0.6)
    ax.set_xlabel(XLABEL)


def main_result(new, old, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.5), sharex=True, sharey=True)
    for ax, s, title in ((axes[0], old, "Phase 2 lenses (100)"),
                         (axes[1], new, f"Unseen lenses ({new['n_groups']:,})")):
        forest(ax, [("Real vortex", s["trained"]["angular"], BLUE),
                    ("Smeared vortex", s["trained"]["angular_smeared"], ORANGE),
                    ("Difference: arrangement", s["trained"]["arrangement"], AQUA)])
        ax.set_title(title)
    save(fig, out / "angular_effect.png")


def sensitivity(s, out):
    t = s["trained"]
    names = {"angular": "Phase 2 definition (primary)", "angular_rings3": "3-pixel rings",
             "angular_uniform": "Spread evenly over pixels", "angular_sim": "Newly drawn counts",
             "angular_clean": "No noise"}
    entries = [(v, t[k], BLUE if k == "angular" else GREY) for k, v in names.items()]
    entries.append(("3x supersampled, 200 lenses", s["supersampled"]["angular"]["ss3"], GREY))
    fig, ax = plt.subplots(figsize=(7, 3))
    forest(ax, entries)
    ax.set_title("Angular effect of the real vortex, by definition")
    save(fig, out / "sensitivity.png")


def by_length(per_group, groups, out):
    x = np.array([g["half_length"] for g in groups])
    ring = np.mean([g["target_radius"] for g in groups])
    order = np.array_split(np.argsort(x), 10)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    for ax, k, color, title in ((axes[0], "angular", BLUE, "Real vortex"),
                                (axes[1], "angular_smeared", ORANGE, "Smeared vortex")):
        y = np.array([r[k] for r in per_group])
        ax.plot(x, y, "o", ms=2.5, color=color, alpha=0.3, mew=0)
        ax.plot([x[i].mean() for i in order], [y[i].mean() for i in order], "-o", color=INK,
                lw=2, ms=5, mec="white", label="Mean of each tenth")
        ax.axvline(ring, color="#c8c8c8", lw=1, zorder=0)
        ax.axhline(0, color="#c8c8c8", lw=1, zorder=0)
        ax.set(xscale="log", title=title, xlabel="Vortex half-length, arcsec (line: ring radius)")
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    axes[0].set_ylabel("Angular effect per lens, logits")
    axes[0].legend(loc="lower left")
    save(fig, out / "by_vortex_length.png")


def example(renders, groups, out):
    """The first group with a vortex shorter than 0.1 arcsec and the first near the ring."""
    picks = [next(g for g in groups if g["half_length"] < 0.1),
             next(g for g in groups if 0.8 < g["half_length"] < 1.3)]
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.3))
    for row, g in zip(axes, picks):
        n = int(g["group"])
        with np.load(renders / f"groups_{n // 10 * 10:04}.npz") as z:
            i = list(z["groups"]).index(n)
            m, t = z["models"][i], z["exposure"][i]
        d, s = (t * (x - m[0]) for x in m[1:])
        rd, rs = (ae.spread(v, m[0], ae.BINS) for v in (d, s))
        lim = np.quantile(np.abs(d), 0.998)
        row[0].imshow(m[0], cmap="gray", origin="lower")
        for ax, v in zip(row[1:], (d, rd, s, rs)):
            ax.imshow(v, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
        row[0].set_ylabel(f"Half-length {g['half_length']:.2f}″")
    for ax, title in zip(axes[0], ("Smooth lens", "Real vortex\nminus smooth",
                                   "Same, angular\nstructure removed", "Smeared vortex\nminus smooth",
                                   "Same, angular\nstructure removed")):
        ax.set_title(title, fontsize=9)
    for ax in axes.ravel():
        ax.set(xlim=(30, 119), ylim=(30, 119), xticks=[], yticks=[])
    save(fig, out / "construction.png")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--old-summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figures", type=Path, required=True)
    a = p.parse_args()
    new, old = (json.loads(f.read_text()) for f in (a.out / "summary.json", a.old_summary))
    groups = read_csv(a.out / "groups.csv")
    a.figures.mkdir(parents=True, exist_ok=True)
    main_result(new, old, a.figures)
    sensitivity(new, a.figures)
    by_length(read_csv(a.out / "per_group.csv"), groups, a.figures)
    example(a.renders, groups, a.figures)


if __name__ == "__main__":
    main()
