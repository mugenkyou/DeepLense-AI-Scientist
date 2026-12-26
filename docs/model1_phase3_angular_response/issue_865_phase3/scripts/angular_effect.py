"""Angular effect of ring-matched axion substructure on the CNNs (#865 Phase 3).

Forward passes only. ``margin = z_axion - z_no_sub``. With T the observed counts of the
smooth twin, D the noiseless light difference (in counts) and R(D) the same with its angular
structure removed (Phase 2's ``ring_spread``), each column is ``margin(image) - margin(T)``:

* ``axion``, ``axion_rings``              T + D and T + R(D); their difference is Phase 2's endpoint
* ``smeared``, ``smeared_rings``          the same for the lens with a smeared vortex
* ``axion_rings3``, ``axion_uniform``     R(D) with 3-pixel rings, or spread evenly over pixels
* ``*_sim``                               newly drawn counts of each noiseless model
* ``*_clean``                             no noise at all, relative to the noiseless twin

    python issue_865_phase3/scripts/angular_effect.py --renders <dir> --checkpoints <dir>
        --out <dir> --device cuda [--part 0/3]

Parts are independent, so they can run side by side or be repeated alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "issue_865_phase2" / "scripts"))
from phase2 import BINS, CLASSES, RING_BINS, ring_spread  # noqa: E402

from common import file_sha256, load_ridge, ridge_scores, write_csv  # noqa: E402

COUNTS = ("no_sub", "axion", "smeared", "axion_rings", "smeared_rings")
AXION = CLASSES.index("axion")


def spread(d, light, bins):
    """Ring totals of ``d`` spread in proportion to ``light``, for any rings."""
    b, n = np.ravel(bins), int(np.max(bins)) + 1
    return light * (np.bincount(b, np.ravel(d), n) / np.bincount(b, np.ravel(light), n))[bins]


def images(models, counts, exposure, draw):
    """``{name: image}``; ``base`` and ``base_clean`` are the two reference images."""
    twin = counts[0, draw].astype(float)
    light = models[0]
    d, s = (exposure * (m - light) for m in models[1:])
    out = {"base": twin,
           "axion": twin + d, "axion_rings": twin + ring_spread(d, light),
           "smeared": twin + s, "smeared_rings": twin + ring_spread(s, light),
           "axion_rings3": twin + spread(d, light, RING_BINS),
           "axion_uniform": twin + spread(d, np.ones_like(light), BINS)}
    out |= {f"{k}_sim": counts[i, draw] for i, k in enumerate(COUNTS) if i}
    if draw == 0:
        clean = exposure * light
        out |= {"base_clean": clean, "axion_clean": clean + d,
                "axion_rings_clean": clean + ring_spread(d, light),
                "smeared_clean": clean + s,
                "smeared_rings_clean": clean + ring_spread(s, light)}
    return out


def main():
    from models import RIDGE_SHA256, all_nets

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--kinds", default="trained", help="trained, random or both, by comma")
    p.add_argument("--part", default="0/1", help="i/n: every n-th render file, from the i-th")
    a = p.parse_args()
    part, parts = map(int, a.part.split("/"))
    path = a.checkpoints / "radial_baseline.npz"
    if file_sha256(path) != RIDGE_SHA256:
        raise SystemExit("unexpected radial_baseline.npz")
    ridge = load_ridge(path)
    nets = [(k, s, n.logits) for k, s, n in all_nets(a.checkpoints, a.device,
                                                     a.kinds.split(","))]
    nets.append(("ridge", "", lambda im: ridge_scores(ridge, im)))
    rows, failed = [], []
    for f in sorted(a.renders.glob("groups_*.npz"))[part::parts]:
        with np.load(f) as z:
            groups, models, counts, exposure = (z[k] for k in (
                "groups", "models", "counts", "exposure"))
            failed += [i for i in json.loads(str(z["info"])) if i["error"]]
        for n, g in enumerate(groups):
            sets = [images(models[n], counts[n], exposure[n], k)
                    for k in range(counts.shape[2])]
            stack = np.stack([im for s in sets for im in s.values()])
            for kind, seed, logits in nets:
                z = logits(stack)
                if not np.isfinite(z).all():
                    raise SystemExit(f"non-finite logits: {kind} {seed}, group {g}")
                margin = iter(z[:, AXION] - z[:, 0])
                for draw, s in enumerate(sets):
                    m = {k: next(margin) for k in s}
                    row = {"model": kind, "seed": seed, "group": int(g), "draw": draw,
                           "margin_twin": m["base"],
                           "margin_twin_clean": m.get("base_clean", "")}
                    for k in sets[0]:
                        if not k.startswith("base"):
                            ref = "base_clean" if k.endswith("_clean") else "base"
                            row[k] = m[k] - m[ref] if k in m else ""
                    rows.append(row)
        print(f.name, len(groups), "groups", flush=True)
    name = a.kinds.replace(",", "-")
    write_csv(a.out / f"effects_{name}_{part}of{parts}.csv", rows)
    print(len(rows), "rows;", len(failed), "failed renders", failed)


if __name__ == "__main__":
    main()
