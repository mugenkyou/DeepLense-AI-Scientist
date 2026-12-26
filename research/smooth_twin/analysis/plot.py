"""Figures: response by vortex length (published logits), and how well each control matches.

    python plot.py ../results ../figures
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e1e0d9"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
results, figures = map(Path, sys.argv[1:3])


def finish(fig, name, axes):
    for ax in axes:
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / name, dpi=180)


bins = json.loads((results / "reanalysis.json").read_text())["bins"][:-1]
x = np.arange(len(bins))
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.7), layout="constrained")
for key, colour, label, dx in (("real_minus_twin", BLUE, "Real vortex", -0.08),
                               ("smeared_minus_twin", ORANGE, "Smeared vortex", 0.08)):
    m = np.array([r[key]["mean"] for r in bins])
    ci = np.array([r[key]["ci95"] for r in bins])
    a.errorbar(x + dx, m, np.abs(ci.T - m), fmt="o-", color=colour, lw=2, ms=6, elinewidth=1.2,
               label=label)
a.axhline(0, color=MUTED, lw=1)
a.set_ylabel("Axion log-odds minus smooth twin (logits)")
a.set_title("Network response", loc="left", fontsize=10)
a.legend(frameon=False)
b.plot(x, [r["median_snr_real_vs_twin"] for r in bins], "o-", color=BLUE, lw=2, ms=6)
b.set(ylim=(0, 19), ylabel="Median image S/N, real vortex vs twin")
b.set_title("Size of the image difference", loc="left", fontsize=10)
for ax in (a, b):
    ax.set_xticks(x, [f"{r['from']:g}–{r['to']:g}\nn={r['n_lenses']}" for r in bins], fontsize=8)
    ax.set_xlabel("Vortex half-length (arcsec)")
finish(fig, "response_by_length.png", (a, b))

rows = []
for file, names in (("pilot_controls.json", ("slope", "annuli")),
                    ("pilot2_controls.json", ("twin", "smear", "positive"))):
    long = [r for r in json.loads((results / file).read_text())["lenses"] if r["half_length"] >= 0.5]
    rows += [(n, [r["controls"][n]["ring_snr"] for r in long]) for n in names]
label = {"twin": "Phase 4 twin", "smear": "Smeared vortex", "slope": "Power-law host",
         "annuli": "9 annuli", "positive": "18 positive annuli"}
order = ["twin", "slope", "smear", "annuli", "positive"]
rows.sort(key=lambda r: -order.index(r[0]))
fig, ax = plt.subplots(figsize=(7, 2.9), layout="constrained")
for i, (n, v) in enumerate(rows):
    ax.plot(np.maximum(v, 0.01), [i] * len(v), "o", ms=5, color=BLUE, alpha=0.35, mew=0)
    ax.plot(max(np.median(v), 0.01), i, "o", ms=9, color=BLUE, mec="white", mew=1.5)
ax.axvline(1, color=MUTED, lw=1)
ax.annotate("limit for the median", (1, 4.42), (1.08, 4.42), fontsize=8, color=MUTED, va="center")
ax.set(xscale="log", ylim=(-0.5, 4.7),
       xlabel="Radial-light difference from the real vortex (ring S/N; large dot: median)")
ax.set_yticks(range(len(rows)), [f"{label[n]} (n={len(v)})" for n, v in rows])
finish(fig, "control_match.png", (ax,))
