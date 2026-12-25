"""What ``ig_over_input`` gives for models that only see the radial profile (#865).

1. Replays the source of the 1.0617 figure quoted in #865: one synthetic 32x32 image and
   a hand-set linear model (not ``radial_baseline.npz``, and not Model I data).
2. Computes the metric for the real ridge baseline, in closed form and with the
   repository's autograd IG, on the 63 agreed images and on all nominal images.
3. Compares it with the committed five-seed measured run, checking first that this
   benchmark gives the same ``input_share`` as the committed files.
4. Shows how much of the counts, inside and outside the annulus, is source light.

    python scripts/issue_865/verify_radial_baseline.py --benchmark <dir> --work <dir> \\
        --ridge radial_baseline.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from common import (
    CLASSES,
    HALFWIDTHS,
    IG_GROUPS,
    MODELS,
    PIXEL,
    RESULTS,
    SEEDS,
    file_sha256,
    load_benchmark,
    load_ridge,
    radial_bins,
    ridge_pixel_weights,
    ridge_scores,
    ring_radius,
    write_csv,
    write_json,
)
from models import RIDGE_SHA256

from dlens.tools._saliency import annulus_mask, annulus_share, integrated_gradients


def ratio(attribution, x, mask):
    return annulus_share(attribution, mask)["share"] / annulus_share(x, mask)["share"]


def ring_only(ridge_weights, images, mask, bins):
    """Mean metric of the ridge cdm score with every bin not wholly in the annulus zeroed.

    Still radial-only, so this shows how high a model without angular sensitivity can go.
    """
    inside = np.array([mask[bins == b].all() for b in range(bins.max() + 1)])
    w = ridge_weights[1] * inside[bins]
    return float(np.mean([ratio(x * w, x, mask) for x in images])) if inside.any() else None


def toy():
    """The synthetic image, model and annulus that give 1.0617."""
    yy, xx = np.indices((32, 32), dtype=np.float64)
    c, ring = 15.5, 9.0
    r = np.hypot(yy - c, xx - c)
    image = 1.35 * np.exp(-((r - ring - 0.5) ** 2) / (2 * 1.2 ** 2))
    image += 0.6 * np.exp(-((yy - c) ** 2 + (xx - c - ring) ** 2) / 2)
    weight = np.exp(-((r - ring) ** 2) / (2 * 1.5 ** 2))
    mask = np.abs(r - ring) <= 2.5
    ig, x = annulus_share(image * weight, mask), annulus_share(image, mask)
    return {"ig_share": ig["share"], "input_share": x["share"],
            "ig_over_input": ig["share"] / x["share"], "upper_bound": 1 / x["share"]}


class Linear(torch.nn.Module):
    """The ridge baseline as a module on raw counts."""

    def __init__(self, ridge):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(ridge_pixel_weights(ridge),
                                                 dtype=torch.float32))
        zero = ridge_scores(ridge, np.zeros((1, 150, 150)))[0]
        self.b = torch.nn.Parameter(torch.tensor(zero, dtype=torch.float32))

    def forward(self, x):
        return torch.einsum("nhw,chw->nc", x[:, 0], self.w) + self.b


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--ridge", type=Path, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    a = p.parse_args()
    if file_sha256(a.ridge) != RIDGE_SHA256:
        raise SystemExit("unexpected radial_baseline.npz")
    ridge = load_ridge(a.ridge)
    weights, module = ridge_pixel_weights(ridge), Linear(ridge).eval()
    _, bench, load = load_benchmark(a.benchmark)
    runs = [json.loads((RESULTS.parent / "model1_measured_run" / f"seed{s}" / "saliency.json")
                       .read_text(encoding="utf-8")) for s in SEEDS]
    committed = {r["sample_id"]: r["annuli"] for r in runs[0]["images"]}
    keys = [k for k in bench if k[2] == "nominal"]
    agreed = [(g, c, cond) for g, c, cond in bench if f"{g:03}_{c}_{cond}" in committed]
    keys += [k for k in agreed if k not in keys]
    rows, worst = [], {"closed_vs_autograd": 0.0, "input_share_vs_committed": 0.0}
    for g, c, cond in keys:
        x, t = load(g, c, cond), CLASSES.index(c)
        ig = x.astype(float) * weights[t]
        sample = f"{g:03}_{c}_{cond}"
        if sample in committed:
            auto, _ = integrated_gradients(module, x, t, steps=16)
            worst["closed_vs_autograd"] = max(worst["closed_vs_autograd"],
                                              float(np.abs(auto - ig).max() / np.abs(ig).max()))
        for w in HALFWIDTHS:
            mask = annulus_mask(x.shape, ring_radius(bench, g) / PIXEL, w / PIXEL)
            share = annulus_share(x, mask)["share"]
            if sample in committed:
                worst["input_share_vs_committed"] = max(
                    worst["input_share_vs_committed"],
                    abs(share - committed[sample][f"{w:g}"]["input_share"]))
            rows.append({"sample": sample, "class": c, "condition": cond, "halfwidth": w,
                         "agreed_63": int(sample in committed), "input_share": share,
                         "ig_over_input": ratio(ig, x, mask), "upper_bound": 1 / share})
    if max(worst.values()) > 1e-5:
        raise SystemExit(f"parity failed: {worst}")
    write_csv(a.out / "radial_baseline_annulus.csv", rows)

    table = []
    for w in HALFWIDTHS:
        for c in CLASSES:
            v = [r for r in rows if r["halfwidth"] == w and r["class"] == c]
            cell = [run["per_class"][f"{w:g}"][c] for run in runs]
            table.append({
                "halfwidth": w, "class": c,
                "ridge_agreed_21": float(np.mean([r["ig_over_input"] for r in v
                                                  if r["agreed_63"]])),
                "ridge_nominal_100": float(np.mean([r["ig_over_input"] for r in v
                                                    if r["condition"] == "nominal"])),
                "upper_bound_agreed_21": float(np.mean([r["upper_bound"] for r in v
                                                        if r["agreed_63"]])),
                "cnn_426_by_seed": [r["mean_ig_over_input"] for r in cell],
                "random_426_by_seed": [r["mean_random_ig_over_input"] for r in cell]})

    with np.load(a.work / "renders.npz") as f:  # load once: each access decompresses
        z = {k: f[k] for k in ("models", "exposure", "counts")}
    light = (z["models"][:, 0] * z["exposure"][:, None, None]).astype(float)
    x = z["counts"][:, 0, 0].astype(float)
    sky = {}
    for w in HALFWIDTHS:
        mask = annulus_mask((150, 150), ring_radius(bench, 0) / PIXEL, w / PIXEL)
        sky[f"{w:g}"] = {
            "count_share": float(np.mean(x[:, mask].sum(1) / x.sum((1, 2)))),
            "upper_bound": float(np.mean(x.sum((1, 2)) / x[:, mask].sum(1))),
            "radial_model_confined_to_annulus": ring_only(
                weights, x, mask, radial_bins(width=float(ridge["bin_width"]))),
            "source_light_share": float(np.mean(light[:, mask].sum(1) / light.sum((1, 2)))),
            "source_fraction_inside": float(np.mean(light[:, mask].sum(1) / x[:, mask].sum(1))),
            "source_fraction_outside": float(np.mean(light[:, ~mask].sum(1)
                                                     / x[:, ~mask].sum(1))),
            # Per-image metric of a map equal to the noiseless source light, on the images
            # that the attribution tests use.
            "source_light_ig_over_input": {name: float(np.mean([ratio(
                z["models"][g, i] * float(z["exposure"][g]),
                z["counts"][g, i, 0].astype(float), mask) for g in IG_GROUPS]))
                for i, name in enumerate(MODELS)}}
    result = {"toy_1.0617": toy(), "parity_max_error": worst, "table": table,
              "no_sub_counts_vs_source_light": sky}
    write_json(a.out / "radial_baseline_summary.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
