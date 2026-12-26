"""How large each network's logits are, from the standard nominal images only.

The class gap is the mean axion log-odds of the 100 nominal axion images minus that of the 100
nominal no-substructure images of the #360 benchmark. No smeared vortex or smooth twin is used,
so this says nothing about the study's contrast.

    python blind_scale.py ../results/loader_validation_gpu.npz ../results/blind_scale.json
"""

import json
import sys

import numpy as np
from nets import ARMS, SEEDS, log_odds

with np.load(sys.argv[1]) as f:
    y = f["labels"]
    gap = {a: [float(v[y == 2].mean() - v[y == 0].mean()) for v in
               (log_odds(f[f"{a}/{s}"]) for s in SEEDS)] for a in ARMS}
reference = np.mean(gap["ref_cnn_ep25_mps"])
out = {a: {"gap_per_network": g, "mean": float(np.mean(g)), "sd": float(np.std(g, ddof=1)),
           "relative_to_phase4_networks": float(np.mean(g) / reference)} for a, g in gap.items()}
open(sys.argv[2], "w", newline="\n").write(json.dumps(out, indent=1) + "\n")
for a, r in out.items():
    print(f"{a:26}{r['mean']:7.2f} sd {r['sd']:5.2f}  x{r['relative_to_phase4_networks']:.2f}")
