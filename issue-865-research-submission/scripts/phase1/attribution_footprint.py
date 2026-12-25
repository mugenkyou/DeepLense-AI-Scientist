"""Does attribution fall on the substructure? Per-image metrics from saved maps (#865).

Models: the five trained CNNs, five randomised CNNs, the ridge ``radial_baseline`` (exact
IG, closed form) and an ``angular_template`` (a positive control: a linear matched filter
for that pair's own signal, with every radial mean removed). Targets: the substructure
class logit, and its contrast with the no_sub logit. ``sham`` rows apply the same
footprint and target to the paired no_sub image, which holds no substructure.

    python scripts/issue_865/attribution_footprint.py --work <dir> --ridge radial_baseline.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from common import (
    CLASSES,
    FOOTPRINTS,
    HALFWIDTHS,
    MODELS,
    PIXEL,
    RESULTS,
    SEEDS,
    SUBS,
    file_sha256,
    footprint_metrics,
    load_ridge,
    radial_bins,
    ridge_pixel_weights,
    write_csv,
)
from models import RIDGE_SHA256

from dlens.tools._saliency import annulus_mask, annulus_share

RING_ARCSEC = 1.2782727390698647  # identical in every group; checked against pairing.json


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--ridge", type=Path, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    a = p.parse_args()
    if file_sha256(a.ridge) != RIDGE_SHA256:
        raise SystemExit("unexpected radial_baseline.npz")
    ridge = ridge_pixel_weights(load_ridge(a.ridge))
    counts = np.load(a.work / "renders.npz")["counts"][:, :, 0].astype(float)
    fp = np.load(a.work / "footprints.npz")
    fp = {k: fp[k] for k in fp.files}
    bins = radial_bins()
    annuli = {w: annulus_mask(bins.shape, RING_ARCSEC / PIXEL, w / PIXEL) for w in HALFWIDTHS}
    rows = []

    def add(model, seed, g, c, signal, image, target, attribution, gap=None):
        x = counts[g, MODELS.index(image)]
        row = {"model": model, "seed": seed, "group": g, "class": c, "signal": signal,
               "image": "sham" if image == "no_sub" else "substructure", "target": target}
        for w, mask in annuli.items():
            row[f"ig_over_input_{w}"] = (annulus_share(attribution, mask)["share"]
                                         / annulus_share(x, mask)["share"])
        for k, name in enumerate(FOOTPRINTS):
            m = footprint_metrics(attribution, x, fp[f"{signal}_{c}_masks"][g, k], bins)
            row |= {f"{key}_{name}": v for key, v in m.items()}
        row["total"] = float(np.sum(attribution, dtype=float))
        row["completeness_gap"] = gap
        rows.append(row)

    def pairs():
        for c in SUBS:
            for signal in ("ring_matched", "nominal"):
                yield c, signal, f"{c}_{signal}"
            yield c, "ring_matched", "no_sub"

    files = [(k, s) for k in ("trained", "random") for s in SEEDS]
    for kind, seed in files:
        z = np.load(a.work / f"ig_{kind}_seed{seed}.npz")
        maps, info, groups = z["maps"].astype(float), z["info"], z["groups"]
        col = {(str(i), int(t)): n for n, (i, t) in enumerate(zip(z["images"], z["targets"]))}
        for n, g in enumerate(groups):
            for c, signal, image in pairs():
                own, none = col[image, CLASSES.index(c)], col[image, 0]
                add(kind, seed, int(g), c, signal, image, "logit", maps[n, own],
                    info[n, own, 2])
                add(kind, seed, int(g), c, signal, image, "contrast",
                    maps[n, own] - maps[n, none], info[n, own, 2] - info[n, none, 2])
    for g in map(int, groups):
        for c, signal, image in pairs():
            x, t = counts[g, MODELS.index(image)], CLASSES.index(c)
            add("radial_baseline", "", g, c, signal, image, "logit", x * ridge[t])
            add("radial_baseline", "", g, c, signal, image, "contrast",
                x * (ridge[t] - ridge[0]))
            add("angular_template", "", g, c, signal, image, "contrast",
                x * fp[f"{signal}_{c}_template"][g])
    write_csv(a.out / "attribution_footprint.csv", rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
