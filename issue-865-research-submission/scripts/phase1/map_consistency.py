"""D4 consistency of predictions and IG maps, and agreement between seeds (#865).

D4: for each turn or flip T, compare IG(x) with T^-1 IG(T x). T is exact on the pixel
grid. ``misaligned`` leaves out T^-1, so it is what agreement looks like when the map
does not follow the image. Prediction invariance (flips, probability change) is reported
separately. Seeds: all pairs of the five #360 checkpoints, and of their randomised twins.

``rho`` is Spearman's rho of |IG| over non-zero pixels, which brightness alone inflates;
``rho_residual`` first divides |IG| by its radial-profile-times-input expectation.
Each model's D4 rows are kept in the work folder, so an interrupted run resumes.

    python scripts/issue_865/map_consistency.py --work <dir> --checkpoints <dir>
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from common import (
    CLASSES,
    D4_GROUPS,
    MODELS,
    RESULTS,
    SEEDS,
    d4,
    d4_inverse,
    radial_bins,
    radial_expectation,
    read_csv,
    spearman,
    write_csv,
)
from models import all_nets, softmax

BINS = radial_bins()


def residual(m, x):
    e = radial_expectation(m, x, BINS)
    return np.divide(np.abs(m), e, out=np.zeros(m.shape), where=e > 0)


def agreement(a, b, x):
    live = x > 0
    return {"rho": spearman(np.abs(a)[live], np.abs(b)[live]),
            "rho_residual": spearman(residual(a, x)[live], residual(b, x)[live])}


def seed_agreement(work: Path):
    counts = np.load(work / "renders.npz")["counts"][:, :, 0].copy()
    rows = []
    for kind in ("trained", "random"):
        z = [np.load(work / f"ig_{kind}_seed{s}.npz") for s in SEEDS]
        maps = [f["maps"].astype(float) for f in z]
        for j, (name, t) in enumerate(zip(z[0]["images"], z[0]["targets"])):
            if t != (0 if name == "no_sub" else CLASSES.index(str(name).split("_")[0])):
                continue  # true-class maps only
            for n, g in enumerate(z[0]["groups"]):
                x = counts[g, MODELS.index(name)].astype(float)
                for a, b in combinations(SEEDS, 2):
                    rows.append({"model": kind, "image": str(name), "group": int(g),
                                 "seed_a": a, "seed_b": b,
                                 **agreement(maps[a][n, j], maps[b][n, j], x)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--groups", type=int, nargs="*", default=list(D4_GROUPS))
    a = p.parse_args()
    counts = np.load(a.work / "renders.npz")["counts"][:, :, 0].copy()
    for kind, seed, net in all_nets(a.checkpoints, a.device):
        part, rows = a.work / f"d4_{kind}_seed{seed}.csv", []
        if part.exists():
            continue
        for name in ("no_sub", "cdm_nominal", "axion_nominal"):
            t = CLASSES.index(name.split("_")[0]) if name != "no_sub" else 0
            for g in a.groups:
                x = counts[g, MODELS.index(name)].astype(np.float32)
                turned = np.stack([d4(x, k) for k in range(8)])
                prob = softmax(net.logits(turned))
                maps = [net.ig(im, t)[0] for im in turned]
                for k in range(1, 8):
                    good = agreement(maps[0], d4_inverse(maps[k], k), x)
                    bad = agreement(maps[0], maps[k], x)
                    rows.append({"model": kind, "seed": seed, "image": name, "group": g,
                                 "transform": k, **good,
                                 **{f"{m}_misaligned": v for m, v in bad.items()},
                                 "prediction_flip": int(prob[k].argmax() != prob[0].argmax()),
                                 "abs_dp_true": float(abs(prob[k, t] - prob[0, t]))})
        write_csv(part, rows)
        print(part.name, flush=True)
    write_csv(a.out / "d4_consistency.csv", [
        r for kind in ("trained", "random") for s in SEEDS
        for r in read_csv(a.work / f"d4_{kind}_seed{s}.csv")])
    write_csv(a.out / "seed_consistency.csv", seed_agreement(a.work))


if __name__ == "__main__":
    main()
