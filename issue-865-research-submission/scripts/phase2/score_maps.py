"""Per-map scores for twin- and blank-baseline IG and the linear controls (#865 Phase 2).

Blank-baseline maps are read from Phase 1's files and scored with their own input
difference, the counts. Linear controls have exact IG, ``delta * weights``: ``ridge`` (radial
only), ``template`` (angular only, built from the substructure itself) and ``unit`` (the same
gradient everywhere, which shows what the geometry alone produces).

    python issue_865_phase2/scripts/score_maps.py --work <phase 1 work> --maps <dir>
        --ridge <dir>/radial_baseline.npz --out issue_865_phase2/results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from phase2 import (
    BASELINES,
    CLASSES,
    MODELS,
    PAIRS,
    Data,
    contrast_target,
    control_region,
    metrics,
    strata,
)

from common import file_sha256, load_ridge, ridge_pixel_weights, spearman, write_csv


def main():
    from models import RIDGE_SHA256

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--ridge", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if file_sha256(a.ridge) != RIDGE_SHA256:
        raise SystemExit("unexpected radial_baseline.npz")
    ridge = ridge_pixel_weights(load_ridge(a.ridge))
    files = sorted(a.maps.glob("twin_ig_*_seed*.npz"))
    groups = np.load(files[0])["groups"]
    data = Data(a.work, groups)
    with np.load(a.work / "footprints.npz") as z:
        masks = {q: z[f"{q[1]}_{q[0]}_masks"][groups] for q in PAIRS}
        weights = {q: z[f"{q[1]}_{q[0]}_template"][groups].astype(float) for q in PAIRS}
    regions = {}
    for q in PAIRS:
        for n, g in enumerate(groups):
            labels = strata(data.twin_model(n, q))
            m = masks[q][n]
            regions[q, n] = labels, control_region(m[0], m[1], labels, int(g))
    rows = []

    def add(model, seed, n, q, baseline, ig, x, base, gap=None, rho=None):
        labels, control = regions[q, n]
        rows.append({"model": model, "seed": seed, "group": int(groups[n]), "class": q[0],
                     "signal": q[1], "baseline": baseline, "completeness_gap": gap,
                     "rho_with_blank_map": rho,
                     **metrics(ig, x - base, x, masks[q][n], labels, control)})

    for path in files:
        _, _, kind, seed = path.stem.split("_")
        seed = int(seed[4:])
        with np.load(path) as z:
            maps, info = z["maps"].astype(float), z["info"]
        with np.load(a.work / f"ig_{kind}_seed{seed}.npz") as z:
            if not np.array_equal(z["groups"], groups):
                raise SystemExit("Phase 1 and Phase 2 maps cover different groups")
            blank, gaps = z["maps"].astype(float), z["info"][..., 2]
            col = {(str(i), int(t)): k for k, (i, t) in enumerate(zip(z["images"], z["targets"]))}
        for n in range(len(groups)):
            for i, q in enumerate(PAIRS):
                own, none = col[q[2], contrast_target(q)], col[q[2], 0]
                b = blank[n, own] - blank[n, none]
                x, twin = data.ends(n, q, "twin")
                add(kind, seed, n, q, "blank", b, x, 0 * x, gaps[n, own] - gaps[n, none])
                for j, name in enumerate(BASELINES):
                    m, (hi, lo) = maps[n, i, j], data.ends(n, q, name)
                    live = hi != lo
                    add(kind, seed, n, q, name, m, hi, lo, info[n, i, j, 2],
                        spearman(np.abs(m)[live], np.abs(b)[live]) if name != "noise" else None)
                if q[3] == "no_sub":  # difference of two blank maps: sums to the same effect
                    b0 = blank[n, col["no_sub", contrast_target(q)]] - blank[n, col["no_sub", 0]]
                    add(kind, seed, n, q, "blank_difference", b - b0, x, twin)
        print(path.name, flush=True)
    for n in range(len(groups)):
        for q in PAIRS:
            t = CLASSES.index(q[0])
            for name in ("blank", *BASELINES):
                x, base = data.ends(n, q, "twin" if name == "blank" else name)
                base = 0 * x if name == "blank" else base
                for model, w in (("ridge", ridge[t] - ridge[0]), ("template", weights[q][n]),
                                 ("unit", 1.0)):
                    add(model, "", n, q, name, (x - base) * w, x, base)
    write_csv(a.out / "map_scores.csv", rows)
    pairs = []
    for q in PAIRS:
        for n, g in enumerate(groups):
            x, twin = data.ends(n, q, "twin")
            d, held = data.expected(n, q), data.ends(n, q, "held")[1]
            sub, smooth = (data.models[n, MODELS.index(k)] for k in q[2:])
            m = masks[q][n, 0]
            pairs.append({
                "class": q[0], "signal": q[1], "group": int(g), "exposure": data.exposure[n],
                "signal_share_of_abs_delta": np.abs(d).sum() / np.abs(x - twin).sum(),
                "corr_delta_expected": np.corrcoef((x - twin).ravel(), d.ravel())[0, 1],
                "flux_ratio": sub.sum() / smooth.sum(),
                "held_min_count": held.min(), "held_negative_pixels": int((held < -0.5).sum()),
                "footprint_pixels": int(m.sum()), "control_pixels": int(regions[q, n][1].sum())})
    write_csv(a.out / "pair_properties.csv", pairs)
    print(len(rows), "map rows")


if __name__ == "__main__":
    main()
