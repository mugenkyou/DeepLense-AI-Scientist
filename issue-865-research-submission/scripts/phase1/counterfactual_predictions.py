"""Do predictions depend on the substructure? Logits on paired counterfactuals (#865).

Scores all seven renders of every group, four noise draws each, with the five trained
CNNs and the ridge baseline, plus the benchmark images after an azimuthal scramble
(pixels shuffled inside 1-pixel radial bins). Checks per-seed accuracy against
``docs/model1_reference_run/metrics.json`` first and stops on any difference.

    python scripts/issue_865/counterfactual_predictions.py --work <dir> --checkpoints <dir>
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
    load_ridge,
    radial_bins,
    ridge_scores,
    scramble,
    write_csv,
)
from models import all_nets


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--development", action="store_true", help="skip the accuracy parity check")
    a = p.parse_args()
    counts = np.load(a.work / "renders.npz")["counts"].astype(np.float32)
    n_groups, n_models, n_draws = counts.shape[:3]
    bins = radial_bins()
    shuffled = np.stack([[scramble(counts[g, m, 0], bins, np.random.default_rng([865, g, m]))
                          for m in range(n_models)] for g in range(n_groups)])
    ridge = load_ridge(a.checkpoints / "radial_baseline.npz")
    scorers = [("trained", s, net.logits) for _, s, net in
               all_nets(a.checkpoints, a.device, kinds=("trained",))]
    scorers.append(("radial_baseline", "", lambda x: ridge_scores(ridge, x)))
    truth = [0 if m == "no_sub" else CLASSES.index(m.split("_")[0]) for m in MODELS]
    reference = json.loads((RESULTS.parent / "model1_reference_run" / "metrics.json")
                           .read_text(encoding="utf-8"))
    rows, parity = [], []
    for kind, seed, score in scorers:
        z = score(counts.reshape(-1, 150, 150)).reshape(n_groups, n_models, n_draws, 3)
        zs = score(shuffled.reshape(-1, 150, 150)).reshape(n_groups, n_models, 3)
        for cond in ("nominal", "ring_matched"):
            use = [0, MODELS.index(f"cdm_{cond}"), MODELS.index(f"axion_{cond}")]
            acc = float(np.mean([z[:, m, 0].argmax(-1) == truth[m] for m in use]))
            if kind == "trained":
                want = reference["cnn_medium_s4"][cond]["per_seed"][str(seed)]["accuracy"]
            else:
                want = reference["radial_brightness_baseline"][cond]["accuracy"]
            parity.append({"model": kind, "seed": seed, "condition": cond, "accuracy": acc,
                           "published": want})
            if not a.development and abs(acc - want) > 1e-9:
                raise SystemExit(f"accuracy parity failed: {parity[-1]}")
        for g in range(n_groups):
            for m, name in enumerate(MODELS):
                for k in range(n_draws + 1):
                    v = z[g, m, k] if k < n_draws else zs[g, m]
                    rows.append({"model": kind, "seed": seed, "group": g, "image": name,
                                 "draw": k if k < n_draws else "scrambled",
                                 **{f"z_{c}": v[i] for i, c in enumerate(CLASSES)}})
    write_csv(a.out / "counterfactual_logits.csv", rows)
    write_csv(a.out / "accuracy_parity.csv", parity)
    print(f"{len(rows)} rows; accuracy parity over {len(parity)} cells")


if __name__ == "__main__":
    main()
