"""Checks chosen AFTER seeing the results. Descriptive only; no decision uses them.

* the change by angle from the shear axis, split into quadrupole and finer structure;
* the whole vortex against its smeared version, as change from the smooth twin;
* how ordinary the noiseless inputs are for the CNNs.

    python post_hoc.py ../results
"""

import sys
from pathlib import Path

import analyse
import numpy as np
from analyse import AT, CONTRASTS, METRICS, describe, table
from common import read_csv, write_json

out = Path(sys.argv[1])
z = np.load(out / "raw_logits.npz")["logits"][..., :5, :].astype(float)
lens = read_csv(out / "groups.csv")
length, angle = (np.array([r[k] for r in lens]) for k in ("half_length", "angle"))
away = np.degrees(np.minimum(angle, np.pi - angle))
long = length >= analyse.MIN_LENGTH
f = METRICS["log_odds"](z)
CONTRASTS |= {"vortex": (["orig"], ["twin"]), "vortex_smeared": (["smear"], ["twin"])}
result = {"by_angle": [
    {"from": lo, "to": lo + 30, **{c: describe(table(f, c)[:, long & (away >= lo) & (away < hi)])
                                   for c in ("rearranged", "rotated", "quadrupole_removed",
                                             "fine_removed")}}
    for lo, hi in ((0, 30), (30, 60), (60, 91))]}
for name, m in (("long", long), ("short", ~long)):
    result[f"vortex_{name}"] = {c: describe(table(f, c)[:, m]) for c in ("vortex", "vortex_smeared")}
p = METRICS["probability"](z)
result["original_long"] = {k: {
    "axion_probability": float(p[long][:, AT["orig"], i].mean()),
    "log_odds": float(f[long][:, AT["orig"], i].mean()),
    "class_shares": [float((z[long][:, AT["orig"], i].argmax(-1) == c).mean()) for c in range(3)]}
    for k, i in analyse.INPUTS.items()}
write_json(out / "post_hoc.json", result)
for r in result["by_angle"]:
    for c in ("rearranged", "rotated", "quadrupole_removed", "fine_removed"):
        s = r[c]
        print(r["from"], c, s["n_groups"], round(s["mean"], 3), np.round(s["group_ci95"], 3), np.round(s["seed_ci95"], 3))
for k in ("vortex_long", "vortex_short"):
    for c, s in result[k].items():
        print(k, c, round(s["mean"], 3), np.round(s["group_ci95"], 3), np.round(s["seed_ci95"], 3))
print(result["original_long"])
