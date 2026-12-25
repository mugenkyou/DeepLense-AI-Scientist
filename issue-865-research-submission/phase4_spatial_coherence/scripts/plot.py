"""Figures of Phase 4, drawn from ``results`` and, for the example lens, one render file.

    python plot.py --renders <dir> --results ../results --figures ../figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import analyse  # noqa: F401  (adds the earlier phases to the path)
import numpy as np
from arms import IMAGES
from common import SEEDS, read_csv
from plot_figures import AQUA, BLUE, GREY, INK, ORANGE, dots, plt, save

XLABEL = "Change in axion log-odds from the original lens, logits"
ZERO = {"color": "#c8c8c8", "lw": 1, "zorder": 0}


def forest(ax, stats, rows):
    band = analyse.SMALLEST
    ax.axvspan(-band, band, color="#f0f0f0", zorder=-1, lw=0)
    ax.axvline(0, **ZERO)
    for y, (key, _, color) in enumerate(rows):
        dots(ax, -y, stats[key], color)
    ax.set_yticks(-np.arange(len(rows)), [r[1] for r in rows])
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.set_xlabel(XLABEL)


def primary(s, out):
    rows = [("rearranged", "Pairs at random angles (primary)", BLUE),
            ("dispersed", "Pairs evenly dispersed", BLUE),
            ("independent", "Every point at a random angle", BLUE),
            ("smeared", "Smeared into circles", BLUE),
            ("fine_removed", "Only the quadrupole kept", BLUE),
            ("rotated", "Control: intact line, new direction", GREY),
            ("no_substructure", "Scale: vortex removed", ORANGE)]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    forest(ax, s["long"]["log_odds/noisy"], rows)
    ax.set_title(f"Same masses and radii, different angles ({s['n_long']} lenses, L ≥ 0.5″)")
    fig.text(0.01, -0.03, "Dot: mean. Line: 95% interval over lenses. Open dots: the five CNNs. "
             "Band: below the smallest effect of interest.", color="#666666", fontsize=8)
    save(fig, out / "primary_result.png")


def per_lens(rows, out):
    long = [r for r in rows if r["long"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    bins = np.linspace(-3, 3, 61)
    for key, name, color in (("rearranged", "Rearranged", BLUE),
                             ("no_substructure", "Vortex removed", ORANGE)):
        v = np.clip([r[key] for r in long], bins[0], bins[-1])
        axes[0].hist(v, bins, histtype="step", lw=2, color=color, label=name)
    axes[0].axvline(0, **ZERO)
    axes[0].set(title="Per lens, mean of five CNNs (ends include outliers)", xlabel=XLABEL,
                ylabel="Lenses")
    axes[0].legend(loc="upper left")
    axes[1].axhline(0, **ZERO)
    axes[1].plot([r["half_length"] for r in rows], [r["rearranged"] for r in rows], "o", ms=2.5,
                 color=BLUE, alpha=0.4, mew=0)
    axes[1].axvline(analyse.MIN_LENGTH, color=GREY, lw=1, ls="--")
    axes[1].set(xscale="log", title="All lenses, by vortex half-length",
                xlabel="Half-length L, arcsec (dashed: primary cut)", ylabel="Change, rearranged")
    axes[1].set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    axes[1].minorticks_off()
    fig.tight_layout()
    save(fig, out / "per_lens.png")


def configuration(s, out):
    noisy, phys = s["long"]["log_odds/noisy"], s["physics"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True)
    dose = [("wedge30", "wedge30"), ("wedge60", "wedge60"), ("rearranged", "rearr0"),
            ("dispersed", "disp")]
    x = [1.0] + [phys[i]["mean_order2"] for _, i in dose]
    for seed in SEEDS:
        axes[0].plot(x, [0] + [noisy[c]["per_seed"][seed] for c, _ in dose], color=GREY, lw=1)
    axes[0].plot(x, [0] + [noisy[c]["mean"] for c, _ in dose], "o-", color=BLUE, lw=2, ms=7,
                 mec="white")
    axes[0].invert_xaxis()
    axes[0].set(title="By remaining alignment (grey: each CNN)",
                xlabel="Angular order (1 = line, 0 = dispersed)",
                ylabel="Change in axion log-odds")
    rows = [r for r in s["by_length"] if r["n"]]
    for key, name, color, shift in (("rearranged", "Rearranged", BLUE, -0.08),
                                    ("rotated", "Intact line, new direction", GREY, 0.08)):
        for i, r in enumerate(rows):
            axes[1].plot([i + shift] * 2, r[key]["group_ci95"], color=color, lw=2)
            axes[1].plot(i + shift, r[key]["mean"], "o", ms=7, color=color, mec="white",
                         label=name if not i else None)
    axes[1].set_xticks(range(len(rows)), [f"{r['from']}–{r['to']}" for r in rows], fontsize=8)
    axes[1].set(title="By vortex half-length", xlabel="L, arcsec")
    axes[1].legend(loc="best")
    for ax in axes:
        ax.axhline(0, **ZERO)
    fig.tight_layout()
    save(fig, out / "by_configuration.png")


def construction(renders, out):
    """The first lens whose half-length is between 1.2 and 1.6 arcsec: chosen by rule."""
    for path in sorted(renders.glob("groups_*.npz")):
        with np.load(path) as f:
            info = [i for i in json.loads(str(f["info"])) if not i["error"]]
            hit = [n for n, i in enumerate(info) if 1.2 <= i["half_length"] <= 1.6]
            if hit:
                models, group = f["models"][hit[0]].astype(float), info[hit[0]]["group"]
                break
    names = {"orig": "Original line", "rearr0": "Rearranged", "disp": "Dispersed",
             "rot0": "Intact, new direction", "smear": "Smeared", "quad": "Quadrupole only"}
    twin = models[IMAGES.index("twin")]
    top = max(np.abs(models[IMAGES.index(k)] - twin).max() for k in names) * 0.6
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.3))
    for ax, (k, name) in zip(axes.T, names.items()):
        m = models[IMAGES.index(k)]
        ax[0].imshow(m, origin="lower", cmap="Greys_r")
        ax[1].imshow(m - twin, origin="lower", cmap="RdBu_r", vmin=-top, vmax=top)
        ax[0].set_title(name)
    axes[0, 0].set_ylabel("Noiseless image")
    axes[1, 0].set_ylabel("Minus smooth twin")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[], xlim=(30, 120), ylim=(30, 120))
    fig.suptitle(f"Lens {group}: every column has the same masses at the same radii", x=0.01,
                 ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out / "construction.png")


def cdm_alignment(s, out):
    t = s["long"]["log_odds/noisy"]
    fig, ax = plt.subplots(figsize=(7.6, 1.9))
    forest(ax, t, [("cdm_aligned", "CDM subhaloes put on a line", AQUA),
                   ("cdm_rearranged", "Check: CDM at new random angles", GREY)])
    ax.set_title("Coherent arm: does alignment look like axion?")
    save(fig, out / "cdm_alignment.png")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--figures", type=Path, required=True)
    a = p.parse_args()
    a.figures.mkdir(parents=True, exist_ok=True)
    s = json.loads((a.results / "summary.json").read_text(encoding="utf-8"))
    primary(s, a.figures)
    per_lens(read_csv(a.results / "per_lens.csv"), a.figures)
    configuration(s, a.figures)
    cdm_alignment(s, a.figures)
    construction(a.renders, a.figures)


if __name__ == "__main__":
    main()
