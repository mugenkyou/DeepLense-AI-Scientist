"""Does the prediction change when only some twin pixels get substructure? (#865 Phase 2)

Forward passes only, 100 groups and Phase 1's four noise draws. Starting from the smooth
twin's counts, with ``x`` the paired substructure image and ``D`` its noiseless excess:

* ``full``       every pixel from x
* ``footprint``  only the 50% footprint from x
* ``control``    only an equal region matched on radius and brightness from x
* ``outside``    everything but the footprint from x
* ``clumpy``     twin + D
* ``ring_only``  twin + D with its angular structure removed (every ring total kept)

``clumpy - ring_only`` is zero for any model that sees only ring means.

    python issue_865_phase2/scripts/patch_test.py --work <phase 1 work> --checkpoints <dir>
        --out issue_865_phase2/results --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from phase2 import PAIRS, Data, contrast_target, control_region, ring_spread, strata

from common import file_sha256, load_ridge, ridge_scores, write_csv

VARIANTS = ("twin", "full", "footprint", "control", "outside", "clumpy", "ring_only")


def variants(data, n, q, draw, footprint, control):
    x, twin = data.ends(n, q, "twin", draw)
    d = data.expected(n, q)
    return np.stack([twin, x, np.where(footprint, x, twin), np.where(control, x, twin),
                     np.where(footprint, twin, x), twin + d,
                     twin + ring_spread(d, data.twin_model(n, q))])


def main():
    from models import RIDGE_SHA256, all_nets

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--groups", type=int, default=100)
    a = p.parse_args()
    path = a.checkpoints / "radial_baseline.npz"
    if file_sha256(path) != RIDGE_SHA256:
        raise SystemExit("unexpected radial_baseline.npz")
    ridge = load_ridge(path)
    nets = [(k, s, net.logits) for k, s, net in all_nets(a.checkpoints, a.device)]
    nets.append(("ridge", "", lambda im: ridge_scores(ridge, im)))
    with np.load(a.work / "footprints.npz") as z:
        masks = {q: z[f"{q[1]}_{q[0]}_masks"] for q in PAIRS}
    rows = []
    for start in range(0, a.groups, 10):  # ten groups at a time keeps memory small
        data = Data(a.work, range(start, min(start + 10, a.groups)))
        images, keys = [], []
        for n, g in enumerate(data.groups):
            for q in PAIRS:
                m = masks[q][g]
                control = control_region(m[0], m[1], strata(data.twin_model(n, q)), g)
                for draw in range(data.counts.shape[2]):
                    images.append(variants(data, n, q, draw, m[0], control))
                    keys.append((g, q, draw))
        images = np.concatenate(images)
        for kind, seed, logits in nets:
            z = logits(images).reshape(len(keys), len(VARIANTS), 3)
            for (g, q, draw), v in zip(keys, z):
                margin = v[:, contrast_target(q)] - v[:, 0]
                rows.append({"model": kind, "seed": seed, "group": g, "class": q[0],
                             "signal": q[1], "draw": draw, "margin_twin": margin[0],
                             **{k: margin[i] - margin[0] for i, k in enumerate(VARIANTS) if i}})
        print("groups", start, "to", data.groups[-1], flush=True)
    write_csv(a.out / "patch_effects.csv", rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
