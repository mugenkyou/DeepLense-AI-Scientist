"""Repeat noise draw 0 on the CPU for every group (#865 Phase 3).

GPU convolutions differ from the CPU by up to about 0.006 logits per value. The CPU agrees
with float64 to 1e-4, so this shows whether the GPU error reaches the averages.

    python issue_865_phase3/scripts/cpu_check.py --renders <dir> --checkpoints <dir>
        --out <dir> --seed 0
"""

import argparse
from pathlib import Path

import angular_effect as ae
import numpy as np
import torch

from common import write_csv
from models import Net

KEYS = ("base", "axion", "axion_rings", "smeared", "smeared_rings")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    net, rows = Net(a.checkpoints, a.seed, "cpu"), []
    for f in sorted(a.renders.glob("groups_*.npz")):
        with np.load(f) as z:
            groups, models, counts, exposure = (z[k] for k in (
                "groups", "models", "counts", "exposure"))
        stack = [ae.images(m, c, t, 0) for m, c, t in zip(models, counts, exposure)]
        z = net.logits(np.stack([im[k] for im in stack for k in KEYS]))
        margin = (z[:, ae.AXION] - z[:, 0]).reshape(-1, len(KEYS))
        rows += [{"seed": a.seed, "group": int(g),
                  **{k: m[i] - m[0] for i, k in enumerate(KEYS) if i}}
                 for g, m in zip(groups, margin)]
    write_csv(a.out / f"cpu_seed{a.seed}.csv", rows)


if __name__ == "__main__":
    main()
