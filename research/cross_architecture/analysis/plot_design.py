"""Figure: logit scale per architecture, and what a fixed 0.1-logit limit does to it.

    python plot_design.py ../results ../figures/design.png
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from simulate_design import MEAN, run  # noqa: E402

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e1e0d9"
LABEL = {"ref_cnn_ep25_mps": "CNN, 25 ep (Phases 3, 4)", "cnn_medium_s4_ep25_t4": "CNN, 25 ep (T4)",
         "cnn_medium_s4_ep60": "CNN, 60 ep", "resnet_small_s4_ep60": "ResNet, 60 ep",
         "c4_equiv_matched_ep60": "C4, 60 ep", "hybrid_matched_256_ep60": "Hybrid, 60 ep",
         "c4_equiv_small_ep60": "C4 small, 60 ep"}
results, target = map(Path, sys.argv[1:3])
scale = json.loads((results / "blind_scale.json").read_text())
base = scale["ref_cnn_ep25_mps"]["mean"]

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
for i, k in enumerate(reversed(LABEL)):
    g = np.array(scale[k]["gap_per_network"]) / base
    a.plot(g, [i] * 5, "o", ms=5, color=BLUE, alpha=0.35, mew=0)
    a.plot(g.mean(), i, "o", ms=9, color=BLUE, mec="white", mew=1.5)
a.axvline(1, color=MUTED, lw=1, zorder=0)
a.set_yticks(range(len(LABEL)), [LABEL[k] for k in reversed(LABEL)])
a.set_xlabel("Axion vs no-substructure gap, relative to the\nPhase 4 networks (large: mean of 5 networks)")
a.set_title("Measured on standard images", loc="left", fontsize=10)

rng = np.random.default_rng(7)
x = np.array([0.3, 0.6, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.6])
y = [100 * run(rng, 460, MEAN, s, reps=600)["p_no_meaningful_effect"] for s in x]
b.plot(x, y, "-o", color=BLUE, lw=2, ms=5)
for k, dy in (("cnn_medium_s4_ep60", 6), ("resnet_small_s4_ep60", 6), ("c4_equiv_matched_ep60", 6)):
    s = scale[k]["relative_to_phase4_networks"]
    h = np.interp(s, x, y)
    b.plot(s, h, "o", ms=9, color="white", mec=INK, mew=1.5)
    b.annotate(LABEL[k], (s, h), (s + 0.08, h + dy), fontsize=8)
b.set(xlabel="Logit scale relative to the Phase 4 networks", ylim=(-3, 103),
      ylabel="Chance of concluding 'no meaningful effect'\nwith a fixed 0.1-logit limit (%)")
b.set_title("Simulated: same relative effect as Phase 4 (−6%)", loc="left", fontsize=10)
for ax in (a, b):
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(target, dpi=180)
np.savetxt(results / "figure_power_curve.csv", np.c_[x, y], delimiter=",", fmt="%.4g",
           header="scale,percent_no_meaningful_effect", comments="", newline="\n")
print(dict(zip(x, np.round(y, 1))))
