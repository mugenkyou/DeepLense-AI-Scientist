"""Measure the twin match on the noiseless images themselves (#865 Phase 2).

The renderer sets the twin's mass from the effective radius, so comparing those two numbers
only repeats its algebra. This measures the images: the light-weighted mean radius, and how
much of the light difference survives averaging around 1-pixel rings.

    python issue_865_phase2/scripts/check_twin_images.py --work <phase 1 work>
        --out issue_865_phase2/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from phase2 import BINS, MODELS, PAIRS, SHAPE

from common import PIXEL, group_bootstrap, write_csv, write_json

RADIUS = np.hypot(*(np.indices(SHAPE) - 74.5)) * PIXEL


def mean_radius(image) -> float:
    return float((RADIUS * image).sum() / image.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with np.load(a.work / "renders.npz") as z:
        models = z["models"]
    rows = []
    for c, s, image, twin in PAIRS:
        for g, m in enumerate(models):
            x, t, base = (m[MODELS.index(k)] for k in (image, twin, "no_sub"))
            rings = np.bincount(BINS.ravel(), (x - t).ravel())
            rows.append({"class": c, "signal": s, "group": g,
                         "radius_image": mean_radius(x), "radius_twin": mean_radius(t),
                         "residual_shift": mean_radius(x) - mean_radius(t),
                         "ring_growth": mean_radius(t) - mean_radius(base),
                         "abs_light_difference": np.abs(x - t).sum() / t.sum(),
                         "radial_fraction": np.abs(rings).sum() / np.abs(x - t).sum()})
    write_csv(a.out / "twin_images.csv", rows)
    out = {}
    for c, s, *_ in PAIRS:
        sub = [r for r in rows if (r["class"], r["signal"]) == (c, s)]
        out[f"{c}_{s}"] = {k: {"mean": float(np.mean([r[k] for r in sub])),
                               "mean_abs": float(np.mean([abs(r[k]) for r in sub])),
                               "group_ci95": group_bootstrap([r[k] for r in sub])}
                           for k in list(rows[0])[3:]}
    write_json(a.out / "twin_images.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
