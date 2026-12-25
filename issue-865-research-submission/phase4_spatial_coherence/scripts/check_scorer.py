"""Rescore old benchmark lenses and compare with Phase 1's saved logits.

    python check_scorer.py <phase 1 renders.npz> <checkpoints> <out.json>
"""

import json
import sys
from pathlib import Path

import numpy as np
import score
from common import MODELS, SEEDS, load_ridge, read_csv

GROUPS = 20
CSV = score.PACKAGE / "results" / "phase1" / "counterfactual_logits.csv"


def main():
    from models import all_nets

    renders, checkpoints, out = map(Path, sys.argv[1:4])
    with np.load(renders) as f:
        x = f["counts"][:GROUPS].astype(np.float32)  # (group, image, draw, H, W)
    nets = [n for _, _, n in all_nets(checkpoints, "cuda", ["trained"])]
    z, _ = score.score(nets, load_ridge(checkpoints / "radial_baseline.npz"), x)
    gap = []
    for r in read_csv(CSV):
        if r["model"] == "trained" and r["group"] < GROUPS and r["image"] in MODELS \
                and isinstance(r["draw"], float):
            i = int(r["group"]), MODELS.index(r["image"]), int(r["draw"]), SEEDS.index(int(r["seed"]))
            gap.append(np.abs(z[i] - [r["z_no_sub"], r["z_cdm"], r["z_axion"]]).max())
    result = {"groups": GROUPS, "compared": len(gap), "max_gap_logits": float(max(gap)),
              "mean_gap_logits": float(np.mean(gap))}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(result)


if __name__ == "__main__":
    main()
