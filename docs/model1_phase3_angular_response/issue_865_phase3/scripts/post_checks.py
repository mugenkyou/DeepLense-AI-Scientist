"""Checks added after the results were known (#865 Phase 3): GPU error and per-lens scatter.

    python issue_865_phase3/scripts/post_checks.py --renders <dir> --checkpoints <dir>
        --out issue_865_phase3/results      (needs a GPU)
"""

import argparse
from pathlib import Path

import angular_effect as ae
import numpy as np
import summarize_phase3 as sp
import torch

from common import SEEDS, read_csv, write_json
from models import Net


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("renders", "checkpoints", "out"):
        p.add_argument(f"--{k}", type=Path, required=True)
    a = p.parse_args()
    with np.load(a.renders / "groups_0660.npz") as z:
        sets = [ae.images(m, c, t, 0) for m, c, t in zip(z["models"], z["counts"],
                                                         z["exposure"])]
    stack = np.stack([s[k] for s in sets for k in ("base", "axion", "axion_rings")])
    gap = {"tf32_on": [], "tf32_off": []}
    for seed in SEEDS:
        cpu = Net(a.checkpoints, seed, "cpu").logits(stack)
        net = Net(a.checkpoints, seed, "cuda")
        for name in gap:
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = (
                name == "tf32_on")
            d = net.logits(stack) - cpu
            gap[name].append(float(np.abs(d[:, ae.AXION] - d[:, 0]).max()))

    rows = read_csv(a.out / "effects.csv")
    sp.ENDPOINTS["spread_images"] = (("axion_rings",), ("smeared_rings",))
    names = ("arrangement", "axion_minus_smeared", "spread_images")
    v = {k: sp.table([r for r in rows if r["model"] == "trained"], k).mean(0) for k in names}
    ridge = sp.table([r for r in rows if r["model"] == "ridge"], "axion_minus_smeared")[0]
    out = {"max_margin_gap_gpu_cpu_by_seed": gap,
           "per_lens_sd": {k: float(x.std(ddof=1)) for k, x in v.items()},
           "correlation_arrangement_spread_images": float(
               np.corrcoef(v["arrangement"], v["spread_images"])[0, 1]),
           "correlation_direct_cnn_ridge": float(
               np.corrcoef(v["axion_minus_smeared"], ridge)[0, 1]),
           "ridge_direct_rms": float(np.sqrt((ridge**2).mean()))}
    write_json(a.out / "post_checks.json", out)
    print(out)


if __name__ == "__main__":
    main()
