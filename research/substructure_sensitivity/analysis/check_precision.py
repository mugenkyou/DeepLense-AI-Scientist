"""CPU against GPU logits (TF32 off) on the first nominal benchmark images.

    python check_precision.py --data <root> --gpu <validate_loader output>.npz --out <json>

Fails unless every gap is below 0.005.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from nets import ARMS, SEEDS, Net

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--gpu", type=Path, required=True)
p.add_argument("--arms", default=",".join(ARMS))
p.add_argument("--images", type=int, default=30)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
    raise SystemExit("FAILED: TF32 is on")
with np.load(a.data / "d1_nominal.npz") as f:
    images = f["images"][:a.images]
out = {}
with np.load(a.gpu) as gpu:
    for arm in a.arms.split(","):
        gap = [float(np.abs(Net(a.data, arm, s).logits(images) - gpu[f"{arm}/{s}"][:a.images]).max())
               for s in SEEDS]
        out[arm] = {"images": a.images, "max_abs_logit_gap_per_network": gap}
        print(arm, max(gap), flush=True)
a.out.write_text(json.dumps(out, indent=1) + "\n", newline="\n")
if not all(g < 0.005 for r in out.values() for g in r["max_abs_logit_gap_per_network"]):
    raise SystemExit("FAILED: CPU and GPU logits differ by 0.005 or more")
