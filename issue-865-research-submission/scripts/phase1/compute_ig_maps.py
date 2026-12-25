"""Integrated Gradients maps for the footprint, deletion and seed experiments (#865).

One ``ig_<trained|random>_seed<N>.npz`` per model, kept outside the repository. Targets
are single logits; IG is linear in the target, so ``z_sub - z_no_sub`` maps are
differences of these. A finished file is skipped, so an interrupted run can be resumed.

    python scripts/issue_865/compute_ig_maps.py --checkpoints <dir> --work <dir> --device cuda
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from common import CLASSES, IG_GROUPS, MODELS
from models import all_nets

#: (image, target class) pairs: each substructure image gets its own class and no_sub.
JOBS = [("no_sub", 0), ("no_sub", 1), ("no_sub", 2)] + [
    (f"{c}_{cond}", t) for c in ("cdm", "axion") for cond in ("nominal", "ring_matched")
    for t in (CLASSES.index(c), 0)]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--groups", type=int, nargs="*", default=list(IG_GROUPS))
    a = p.parse_args()
    counts = np.load(a.work / "renders.npz")["counts"][:, :, 0].copy()
    for kind, seed, net in all_nets(a.checkpoints, a.device):
        out = a.work / f"ig_{kind}_seed{seed}.npz"
        if out.exists():
            continue
        t0, maps, info = time.time(), [], []
        for g in a.groups:
            for name, target in JOBS:
                m, i = net.ig(counts[g, MODELS.index(name)], target)
                maps.append(m)
                info.append([i["score"], i["baseline_score"], i["completeness_gap"]])
        shape = (len(a.groups), len(JOBS))
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, groups=a.groups, images=[j[0] for j in JOBS],
                 targets=[j[1] for j in JOBS],
                 maps=np.array(maps, np.float32).reshape(*shape, 150, 150),
                 info=np.array(info).reshape(*shape, 3))
        os.replace(tmp, out)
        print(f"{out.name}: {len(maps)} maps in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
