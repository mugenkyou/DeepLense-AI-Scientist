"""Recompute the headline from ``raw_logits.npz`` with separate code (NumPy only).

    python verify.py ../results
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
f = np.load(out / "raw_logits.npz")
z, image = f["logits"].astype(float), {str(k): i for i, k in enumerate(f["images"])}
with open(out / "groups.csv", newline="") as fh:
    lens = list(csv.DictReader(fh))
assert [int(r["group"]) for r in lens] == list(f["groups"])
keep = [n for n, r in enumerate(lens) if float(r["half_length"]) >= 0.5]

p = np.exp(z - z.max(-1, keepdims=True))
p = p[..., 2] / p.sum(-1)
odds = np.log(p) - np.log1p(-p)  # logit of the softmax probability of axion


def change(name, n, seed):
    """Mean over the two noise draws of image minus original."""
    return np.mean([odds[n, image[name], d, seed] - odds[n, image["orig"], d, seed]
                    for d in (0, 1)])


summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))["long"]["log_odds/noisy"]
arms = {"rearranged": [f"rearr{k}" for k in range(4)], "rotated": [f"rot{k}" for k in range(4)],
        "dispersed": ["disp"], "independent": ["iid"], "smeared": ["smear"],
        "fine_removed": ["quad"], "no_substructure": ["twin"]}
result = {"n_long": len(keep), "largest_difference": 0.0, "means": {}}
for arm, images in arms.items():
    t = np.array([[np.mean([change(k, n, s) for k in images]) for n in keep] for s in range(5)])
    result["means"][arm] = float(t.mean())
    se = t.mean(0).std(ddof=1) / len(keep) ** 0.5  # normal interval, against the bootstrap
    seed = t.mean(1).std(ddof=1) / 5 ** 0.5 * 2.776445
    want = summary[arm]
    gaps = [abs(t.mean() - want["mean"]), *abs(t.mean(1) - want["per_seed"]),
            abs(t.mean() - seed - want["seed_ci95"][0])]
    result["largest_difference"] = max(result["largest_difference"], *map(float, gaps))
    assert max(gaps) < 1e-6, arm
    assert abs(t.mean() - 1.96 * se - want["group_ci95"][0]) < 0.25 * se, arm
(out / "verification.json").write_text(json.dumps(result, indent=1) + "\n", newline="\n")
print(json.dumps(result, indent=1))
