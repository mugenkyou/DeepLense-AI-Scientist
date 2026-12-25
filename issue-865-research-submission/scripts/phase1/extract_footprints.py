"""Exact substructure footprints from the noiseless renders (#865).

Three signals per substructure class and group:

* ``ring_matched`` (primary): ring_matched - no_sub, scored on ring_matched images;
* ``nominal``: nominal - smooth twin, the local structure at equal effective radius;
* ``naive``: nominal - no_sub, which also contains ring growth (for comparison only).

Writes ``footprints.npz`` to the work folder and ``footprints.csv`` to the results folder.

    python scripts/issue_865/extract_footprints.py --work <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from common import (
    FOOTPRINTS,
    MODELS,
    PIXEL,
    RESULTS,
    SHAPE,
    SUBS,
    angular_template,
    auc,
    footprints,
    radial_bins,
    signal_map,
    write_csv,
)

SIGNALS = {"ring_matched": ("ring_matched", None), "nominal": ("nominal", "smooth_twin"),
           "naive": ("nominal", None)}
MIN_SNR = 5.0
MIN_PIXELS = 5


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    a = p.parse_args()
    z = np.load(a.work / "renders.npz")
    models, counts, exposure = z["models"], z["counts"], z["exposure"]
    bins = radial_bins()
    radius = np.hypot(*(np.indices(SHAPE) - 74.5)) * PIXEL
    n_bins = bins.max() + 1
    rows, arrays = [], {}
    for signal, (image, smooth) in SIGNALS.items():
        for c in SUBS:
            i = MODELS.index(f"{c}_{image}")
            j = MODELS.index(f"{c}_{smooth}") if smooth else 0
            masks, weights = [], []
            for g in range(len(models)):
                d, s = signal_map(models[g, i], models[g, j], exposure[g])
                f = footprints(s)
                w = angular_template(d, s, bins)
                mean = np.bincount(bins.ravel(), s.ravel(), n_bins) / np.bincount(bins.ravel())
                x = counts[g, i, 0].astype(float)
                scores = [(w * counts[g, k]).sum((-2, -1)) for k in (i, j)]
                snr = float(np.sqrt((s ** 2).sum()))
                rows.append({
                    "signal": signal, "class": c, "group": g, "snr": snr,
                    "radial_power_fraction":
                        float((mean[bins] ** 2).sum() / (s ** 2).sum()),
                    **{f"n_{k}": int(f[k].sum()) for k in FOOTPRINTS},
                    **{f"input_share_{k}": x[f[k]].sum() / x.sum() for k in FOOTPRINTS},
                    "f50_in_annulus_0.25":
                        float((np.abs(radius[f["f50"]] - 1.2783) <= 0.25).mean()),
                    "template_auc_4_draws": auc(*scores),
                    "included": bool(snr >= MIN_SNR and f["f50"].sum() >= MIN_PIXELS),
                })
                masks.append(np.stack([f[k] for k in FOOTPRINTS]))
                weights.append(w)
            arrays[f"{signal}_{c}_masks"] = np.stack(masks)
            arrays[f"{signal}_{c}_template"] = np.stack(weights).astype(np.float32)
    np.savez_compressed(a.work / "footprints.npz", **arrays)
    write_csv(a.out / "footprints.csv", rows)
    for signal in SIGNALS:
        for c in SUBS:
            r = [x for x in rows if x["signal"] == signal and x["class"] == c]
            med = {k: round(float(np.median([x[k] for x in r])), 3)
                   for k in ("snr", "radial_power_fraction", "n_f50", "input_share_f50",
                             "f50_in_annulus_0.25", "template_auc_4_draws")}
            print(signal, c, "included", sum(x["included"] for x in r), "of", len(r), med)


if __name__ == "__main__":
    main()
