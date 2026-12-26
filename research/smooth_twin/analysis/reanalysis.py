"""Where the smooth-twin difference of Phase 4 comes from, from its published logits only.

Exploratory: the bins are those of the Phase 4 report, but this split was chosen after seeing
Phase 4's results.

    python reanalysis.py <phase4 results> <phase4 main_scores> ../results/reanalysis.json
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from analyse import length_test
from crossed import summarise

BINS = ((0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 1.8), (1.8, 3.1))
PAIRS = {"real_minus_twin": ("orig", "twin"), "smeared_minus_twin": ("smear", "twin"),
         "real_minus_smeared": ("orig", "smear")}


def main():
    results, scores, target = map(Path, sys.argv[1:4])
    with np.load(results / "raw_logits.npz") as f:
        z, names = f["logits"].astype(float), list(f["images"])
        snr = f["snr_vs_original"]
    with open(results / "groups.csv") as fh:
        length = np.array([float(r["half_length"]) for r in csv.DictReader(fh)])
    radial = np.concatenate([np.load(f)["radial"] for f in sorted(scores.glob("groups_*.npz"))])
    v = (z[..., 2] - np.logaddexp(z[..., 0], z[..., 1]))[:, :, :2].mean(2)
    at = {n: i for i, n in enumerate(names)}

    def light_gap(a, b):
        d = radial[:, at[a]] - radial[:, at[b]]
        return np.sqrt((d**2).sum(1) / (radial[:, at[b]] ** 2).sum(1))

    rows = []
    for lo, hi in (*BINS, (0.5, 3.1)):
        m = (length >= lo) & (length < hi)
        row = {"from": lo, "to": hi, "n_lenses": int(m.sum()),
               "median_snr_real_vs_twin": float(np.median(snr[m][:, at["twin"]]))}
        for k, (a, b) in PAIRS.items():
            s = summarise((v[m][:, at[a], :5] - v[m][:, at[b], :5]).T)
            ridge = v[m][:, at[a], 5] - v[m][:, at[b], 5]
            row[k] = {x: s[x] for x in ("mean", "ci95", "per_network", "lens_sd")} | {
                "ridge_mean": float(ridge.mean()), "relative_light_gap": float(light_gap(a, b)[m].mean())}
        rows.append(row)
    target.write_text(json.dumps({"source": "Phase 4 raw_logits.npz (fee9a61)", "bins": rows},
                                 indent=1) + "\n", newline="\n")
    check = length_test((v[:, at["orig"], :5] - v[:, at["twin"], :5]).T, length)
    (target.parent / "length_test_phase4.json").write_text(json.dumps(
        {"source": "Phase 4 raw_logits.npz (fee9a61); the split was chosen on these data, so this checks "
         "the code, not the claim"} | check, indent=1) + "\n", newline="\n")
    for r in rows:
        print(r["from"], r["to"], r["n_lenses"], f"S/N {r['median_snr_real_vs_twin']:.1f}", *(
            f"{k}: {r[k]['mean']:.3f} [{r[k]['ci95'][0]:.3f}, {r[k]['ci95'][1]:.3f}]" for k in PAIRS))


if __name__ == "__main__":
    main()
