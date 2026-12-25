"""Figures for the Phase 2 report, drawn from the result files and saved maps.

    python issue_865_phase2/scripts/plot_phase2.py --work <phase 1 work> --maps <dir>
        --out issue_865_phase2/results --figures issue_865_phase2/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from phase2 import PAIRS, Data

from plot_figures import AQUA, BLUE, GREY, INK, ORANGE, dots, plt, save

MAIN = "radial_enrichment_f50"
TITLES = {"cdm_nominal": "cdm", "axion_nominal": "axion",
          "cdm_ring_matched": "cdm, ring matched", "axion_ring_matched": "axion, ring matched"}


def localisation(s, out):
    names = {("trained", "blank"): "Trained, blank baseline",
             ("trained", "twin"): "Trained, twin baseline",
             ("random", "blank"): "Randomised, blank", ("random", "twin"): "Randomised, twin",
             ("ridge", "twin"): "Ridge (radial only), twin",
             ("template", "twin"): "Template (ceiling), twin"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, pair in zip(axes, ("cdm_nominal", "axion_nominal")):
        for y, (m, b) in enumerate(names):
            dots(ax, -y, s["maps"][pair][b][m][MAIN],
                 {"trained": BLUE, "random": ORANGE}.get(m, GREY))
        ax.axvline(1, color="#c8c8c8", lw=1, zorder=0)
        ax.set(title=TITLES[pair], xlabel="Footprint score (1 = radial-only model)")
        ax.set_yticks(-np.arange(len(names)), names.values())
    save(fig, out / "localisation.png")


def normaliser(s, out):
    models = {"ridge": "Ridge (radial only)", "unit": "Constant gradient",
              "random": "Randomised CNNs", "trained": "Trained CNNs", "template": "Template"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    for ax, pair in zip(axes, ("cdm_nominal", "axion_nominal")):
        for y, m in enumerate(models):
            cell = s["maps"][pair]["held"][m]
            for dy, k, color, label in ((0.15, "counts_enrichment_f50", ORANGE, "against counts"),
                                        (-0.15, MAIN, BLUE, "against |x − baseline|")):
                ax.plot(cell[k]["mean"], -y + dy, "o", ms=8, color=color, mec="white",
                        label=label if y == 0 else None)
        ax.axvline(1, color="#c8c8c8", lw=1, zorder=0)
        ax.set(title=TITLES[pair], xlabel="Footprint score, noise-held baseline")
        ax.set_yticks(-np.arange(len(models)), models.values())
    axes[0].legend(loc="upper right")
    save(fig, out / "normaliser_trap.png")


def patches(s, out):
    names = {"full": "All pixels", "footprint": "Footprint only",
             "control": "Matched control region", "outside": "All but the footprint",
             "angular": "Angular structure only"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for ax, pair in zip(axes, ("cdm_nominal", "axion_nominal")):
        for y, k in enumerate(names):
            dots(ax, -y, s["patches"][pair]["trained"][k], AQUA if k == "angular" else BLUE)
        ax.axvline(0, color="#c8c8c8", lw=1, zorder=0)
        ax.set(title=TITLES[pair], xlabel=f"Change in z({pair.split('_')[0]}) − z(no_sub)")
        ax.set_yticks(-np.arange(len(names)), names.values())
    save(fig, out / "patch_effects.png")


def example(work, maps, out, group=50, seed=0):
    data = Data(work, [group])
    with np.load(maps / f"twin_ig_trained_seed{seed}.npz") as z:
        ig = z["maps"][list(z["groups"]).index(group)]
    with np.load(work / f"ig_trained_seed{seed}.npz") as z:
        blank = z["maps"][list(z["groups"]).index(group)]
        col = {(str(i), int(t)): k for k, (i, t) in enumerate(zip(z["images"], z["targets"]))}
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.1))
    with np.load(work / "footprints.npz") as f:
        for i, (row, q) in enumerate(zip(axes, PAIRS)):
            x, twin = data.ends(0, q, "twin")
            t = 1 + ("cdm", "axion").index(q[0])
            m = f[f"{q[1]}_{q[0]}_masks"][group, 0]
            for ax, (im, title) in zip(row, (
                    (data.expected(0, q), "Expected substructure counts"),
                    (x - twin, "Observed x − twin"),
                    (blank[col[q[2], t]] - blank[col[q[2], 0]], "IG, blank baseline"),
                    (ig[i, 0], "IG, twin baseline"))):
                top = np.quantile(np.abs(im), 0.998)
                ax.imshow(im[25:125, 25:125], cmap="RdBu_r", origin="lower", vmin=-top, vmax=top)
                ax.contour(m[25:125, 25:125], [0.5], colors=INK, linewidths=0.6)
                ax.set(xticks=[], yticks=[], title=title)
            row[0].set_ylabel(q[0])
    save(fig, out / "example_group050.png")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("work", "maps", "out", "figures"):
        p.add_argument(f"--{k}", type=Path, required=True)
    a = p.parse_args()
    s = json.loads((a.out / "summary.json").read_text(encoding="utf-8"))
    localisation(s, a.figures)
    normaliser(s, a.figures)
    patches(s, a.figures)
    example(a.work, a.maps, a.figures)


if __name__ == "__main__":
    main()
