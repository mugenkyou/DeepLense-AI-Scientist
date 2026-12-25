"""Deletion and insertion curves for IG rankings against controls (#865).

Deleted pixels become zero counts (the blank IG baseline); insertion starts from the
blank image. Pixels are ranked over the whole image and moved in 20 equal steps of the
image's non-zero pixels. The score is the true-class softmax probability, summarised by
the trapezoid area over the fraction moved (0 to 1): lower is better for deletion, higher
for insertion. Rankings: signed IG, |IG|, raw brightness, the ridge baseline's signed IG,
a randomised CNN's |IG|, and the mean curve of three random orders.
Each seed's results are kept in the work folder, so an interrupted run resumes.

    python scripts/issue_865/deletion_insertion.py --work <dir> --checkpoints <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from common import (
    CLASSES,
    MODELS,
    RESULTS,
    SEEDS,
    load_ridge,
    ridge_pixel_weights,
    write_csv,
    write_json,
)
from models import Net, softmax

IMAGES = ("no_sub", "cdm_nominal", "axion_nominal", "cdm_ring_matched", "axion_ring_matched")
STEPS = 20
N_RANDOM = 3


def curve_images(x, ranking):
    """``(deleted, inserted)`` stacks of ``STEPS + 1`` images, highest ranking first."""
    flat = x.ravel()
    live = np.flatnonzero(flat)
    order = live[np.argsort(-ranking.ravel()[live], kind="stable")]
    cuts = np.round(np.linspace(0, live.size, STEPS + 1)).astype(int)
    deleted, inserted = np.repeat(flat[None], STEPS + 1, 0), np.zeros((STEPS + 1, flat.size),
                                                                      flat.dtype)
    for i, n in enumerate(cuts):
        deleted[i, order[:n]] = 0
        inserted[i, order[:n]] = flat[order[:n]]
    return deleted.reshape(-1, *x.shape), inserted.reshape(-1, *x.shape)


def area(p) -> np.ndarray:
    return (p[..., 1:] + p[..., :-1]).mean(-1) / 2


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=RESULTS)
    a = p.parse_args()
    counts = np.load(a.work / "renders.npz")["counts"][:, :, 0].astype(np.float32)
    ridge = ridge_pixel_weights(load_ridge(a.checkpoints / "radial_baseline.npz"))
    for seed in SEEDS:
        part = a.work / f"deletion_seed{seed}.json"
        if part.exists():
            continue
        rows, curves = [], {}
        net = Net(a.checkpoints, seed, a.device)
        z = np.load(a.work / f"ig_trained_seed{seed}.npz")
        zr = np.load(a.work / f"ig_random_seed{seed}.npz")
        maps, maps_r, groups = z["maps"], zr["maps"], z["groups"]
        col = {(str(i), int(t)): n for n, (i, t) in enumerate(zip(z["images"], z["targets"]))}
        for name in IMAGES:
            t = CLASSES.index(name.split("_")[0]) if name != "no_sub" else 0
            j = col[name, t]
            for n, g in enumerate(groups):
                x = counts[g, MODELS.index(name)]
                rng = np.random.default_rng([865, int(g), MODELS.index(name)])
                ranks = {"ig_signed": [maps[n, j]], "ig_abs": [np.abs(maps[n, j])],
                         "brightness": [x], "radial_ig": [x * ridge[t]],
                         "random_model_ig": [np.abs(maps_r[n, j])],
                         "random": [rng.random(x.shape) for _ in range(N_RANDOM)]}
                stack = [im for r in ranks.values() for m in r for im in curve_images(x, m)]
                prob = softmax(net.logits(np.concatenate(stack)))[:, t].reshape(-1, 2, STEPS + 1)
                k = 0
                for ranking, r in ranks.items():
                    c = prob[k:k + len(r)].mean(0)
                    k += len(r)
                    rows.append({"seed": seed, "group": int(g), "image": name,
                                 "ranking": ranking, "p_start": c[0, 0], "p_blank": c[0, -1],
                                 "deletion_auc": float(area(c[0])),
                                 "insertion_auc": float(area(c[1]))})
                    curves.setdefault(f"{name}|{ranking}", []).append(c)
        write_json(part, {"rows": rows,
                          "curves": {k: np.mean(v, 0).tolist() for k, v in curves.items()}})
        print(part.name, flush=True)
    parts = [json.loads((a.work / f"deletion_seed{s}.json").read_text()) for s in SEEDS]
    rows = [r for part in parts for r in part["rows"]]
    write_csv(a.out / "deletion_insertion.csv", rows)
    write_json(a.out / "deletion_insertion_curves.json", {
        "fraction": np.linspace(0, 1, STEPS + 1).tolist(),
        "curves": {k: dict(zip(("deletion", "insertion"),
                               np.mean([part["curves"][k] for part in parts], 0).tolist()))
                   for k in parts[0]["curves"]}})
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
