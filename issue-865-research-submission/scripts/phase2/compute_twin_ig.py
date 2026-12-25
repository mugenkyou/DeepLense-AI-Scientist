"""IG of ``z_c - z_no_sub`` from the smooth twin, for ten CNNs (#865 Phase 2).

Phase 1's checkpoints, normalisation and ``integrated_gradients`` with 256 steps; only the
baseline differs. One file per model in the work folder; finished files are skipped.

    python issue_865_phase2/scripts/compute_twin_ig.py --work <phase 1 work> --maps <dir>
        --checkpoints <dir> --device cuda
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from phase2 import BASELINES, IG_GROUPS, PAIRS, Data, contrast_target

from dlens.tools._saliency import integrated_gradients

STEPS = 256


class Contrast(torch.nn.Module):
    """``(z_1 - z_0, z_2 - z_0)`` as two outputs, so one IG run gives the contrast map."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        z = self.model(x)
        return z[:, 1:] - z[:, :1]


def contrast_ig(net, image, baseline, target: int, steps: int = STEPS):
    return integrated_gradients(Contrast(net.model).eval(), net.normalise(image), target - 1,
                                baseline=net.normalise(baseline), steps=steps, batch_size=32)


def main():
    from models import all_nets

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--groups", type=int, nargs="*", default=list(IG_GROUPS))
    a = p.parse_args()
    a.maps.mkdir(parents=True, exist_ok=True)
    data = Data(a.work, a.groups)
    for kind, seed, net in all_nets(a.checkpoints, a.device):
        out = a.maps / f"twin_ig_{kind}_seed{seed}.npz"
        if out.exists():
            print(out.name, "exists, skipped", flush=True)
            continue
        t0, shape = time.time(), (len(data.groups), len(PAIRS), len(BASELINES))
        maps, info = np.zeros((*shape, 150, 150), np.float32), np.zeros((*shape, 3))
        for n in range(shape[0]):
            for i, pair in enumerate(PAIRS):
                for j, b in enumerate(BASELINES):
                    x, base = data.ends(n, pair, b)
                    maps[n, i, j], r = contrast_ig(net, x, base, contrast_target(pair))
                    info[n, i, j] = r["score"], r["baseline_score"], r["completeness_gap"]
        if not np.isfinite(maps).all():
            raise SystemExit(f"{out.name}: non-finite attribution")
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, groups=data.groups, maps=maps, info=info)
        os.replace(tmp, out)
        print(f"{out.name}: {np.prod(shape)} maps in {time.time() - t0:.0f} s, "
              f"max |gap| {np.abs(info[..., 2]).max():.3f}", flush=True)


if __name__ == "__main__":
    main()
