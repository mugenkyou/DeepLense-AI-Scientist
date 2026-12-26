"""The study's statistics applied to the published Phase 4 logits of the five known networks.

A check of the analysis code on data that is already public, and the source of the variance
components in ``simulate_design.py``. No new image or network is involved.

    python phase4_reanalysis.py <phase4 results dir> ../results/phase4_reanalysis.json
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from analyse import AT, summarise_arm
from nets import log_odds

root = Path(sys.argv[1])
with np.load(root / "raw_logits.npz") as f:
    z, names = f["logits"].astype(float), list(f["images"])
with open(root / "groups.csv") as fh:
    long = np.array([float(r["half_length"]) >= 0.5 for r in csv.DictReader(fh)])
v = log_odds(z[long][:, :, :2]).mean(2)[..., :5]
stored = {"no_sub": "no_sub", "twin": "twin", "real": "orig", "smear": "smear"}
picked = np.empty((len(v), len(AT), 5))
for k, i in AT.items():
    picked[:, i] = v[:, names.index(stored[k])]
out = summarise_arm(picked) | {"source": "Phase 4 raw_logits.npz, fee9a61, L >= 0.5"}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n", newline="\n")
for k in ("arrangement", "vortex"):
    s = out[k]
    print(k, round(s["mean"], 4), np.round(s["ci95"], 4), "df", round(s["df"], 1), s["variance"])
print(out["relative"])
