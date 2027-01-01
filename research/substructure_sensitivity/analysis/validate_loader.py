"""Check the loader against published numbers, on standard benchmark images only.

Scores the 300 nominal images of the #360 benchmark ([360, 2]) and compares every confusion
matrix with the one published for #731 (``docs/model1_phase4_results``). Fails on any difference. These images are not part of the study: none is a
smeared vortex or a smooth twin.

    python validate_loader.py --data <root> --device cuda --out <path without suffix> [--arms a,b]
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from nets import ARMS, SEEDS, Net, Ridge

PUBLISHED = Path(__file__).resolve().parents[3] / "docs/model1_phase4_results/confusion_counts.csv"


def confusion(labels, predicted):
    return np.bincount(3 * labels + predicted, minlength=9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with np.load(a.data / "d1_nominal.npz") as f:
        images, labels = f["images"], f["labels"]
    with open(PUBLISHED) as fh:
        published = {(r["arm"], int(r["seed"])): np.array([int(r[f"cm_{i}{j}"]) for i in range(3)
                                                           for j in range(3)])
                     for r in csv.DictReader(fh)
                     if (r["dataset"], r["condition"]) == ("benchmark_11cond", "nominal")}
    logits, rows = {"ridge": Ridge(a.data).logits(images)}, []
    for arm in a.arms.split(","):
        for s in SEEDS:
            net = Net(a.data, arm, s, a.device)
            net.logits(images[:8])  # warm up before timing
            t0 = time.perf_counter()
            z = net.logits(images)
            dt = time.perf_counter() - t0
            c = confusion(labels, z.argmax(1))
            top = np.sort(z, 1)
            rows.append({"arm": arm, "seed": s, "accuracy": float(c[[0, 4, 8]].sum() / 300),
                         "moved": int(np.abs(c - published[arm, s]).sum() // 2),
                         "smallest_margin": float((top[:, 2] - top[:, 1]).min()),
                         "ms_per_image": 1000 * dt / len(images)})
            logits[f"{arm}/{s}"] = z
            print(json.dumps(rows[-1]), flush=True)
    np.savez_compressed(a.out.with_suffix(".npz"), labels=labels, **logits)
    a.out.with_suffix(".json").write_text(json.dumps(
        {"device": a.device, "rows": rows,
         "tf32": torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32}, indent=1) + "\n", newline="\n")
    if any(r["moved"] for r in rows):
        raise SystemExit("FAILED: a confusion matrix differs from the published one")
    print(len(rows), "confusion matrices reproduced")


if __name__ == "__main__":
    main()
