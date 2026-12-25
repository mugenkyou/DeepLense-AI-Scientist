"""Score the Phase 4 renders with the five #360 CNNs and the ridge. Forward passes only.

Per group and image there are three inputs: two noisy count images and the noiseless one
(exposure times model). Saved per render file: raw logits ``(group, image, input, model,
class)`` with models = seeds 0-4 then the ridge, and the CNNs' 256 pooled features of the
first noisy image, for the out-of-distribution check, and the noiseless radial light
profile. GPU reduced precision (TF32), the
source of Phase 3's 0.009-logit GPU error, is off.

    python score.py --renders <dir> --checkpoints <dir> --out <dir> [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(PACKAGE.parent / "src"),
                str(PACKAGE / "scripts" / "phase1")]

from common import SEEDS, file_sha256, load_ridge, radial_bins, ridge_scores  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
RINGS = radial_bins(width=3.0).ravel()  # the ridge's own 3-pixel rings
MODELS = tuple(f"seed{s}" for s in SEEDS) + ("ridge",)


def read(path):
    """``(groups, (group, image, input, H, W) float32)``."""
    with np.load(path) as f:
        counts, models, exposure = f["counts"], f["models"], f["exposure"]
        clean = models * exposure[:, None, None, None].astype(np.float32)
        return f["groups"], np.concatenate([counts.astype(np.float32), clean[:, :, None]], 2)


def forward(net, images, batch=128):
    """``(logits, features)`` of raw counts; the classifier is the network's last layer."""
    z, h = [], []
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            x = torch.as_tensor(net.normalise(images[i:i + batch]), device=net.device)
            f = net.model[:-1](x[:, None])
            z.append(net.model[-1](f).cpu().numpy())
            h.append(f.cpu().numpy())
    return np.concatenate(z), np.concatenate(h)


def score(nets, ridge, x):
    """Logits ``(..., model, class)`` and features ``(..., model, feature)``."""
    flat = x.reshape(-1, *x.shape[-2:])
    pairs = [forward(n, flat) for n in nets]
    z = np.stack([p[0] for p in pairs] + [ridge_scores(ridge, flat)], 1)
    if not np.isfinite(z).all():
        raise SystemExit("non-finite logits")
    h = np.stack([p[1] for p in pairs], 1)
    return (z.reshape(*x.shape[:-2], *z.shape[1:]).astype(np.float32),
            h.reshape(*x.shape[:-2], *h.shape[1:]).astype(np.float32))


def radial_light(x):
    """Mean of each 3-pixel ring for images ``(..., H, W)``."""
    flat = x.reshape(-1, RINGS.size).astype(float)
    n = np.bincount(RINGS)
    return np.array([np.bincount(RINGS, v) / n for v in flat]).reshape(*x.shape[:-2], -1)


def main():
    from models import RIDGE_SHA256, all_nets

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--kind", default="trained", choices=("trained", "random"))
    a = p.parse_args()
    path = a.checkpoints / "radial_baseline.npz"
    if file_sha256(path) != RIDGE_SHA256:
        raise SystemExit("unexpected radial_baseline.npz")
    ridge = load_ridge(path)
    nets = [n for _, _, n in all_nets(a.checkpoints, a.device, [a.kind])]
    a.out.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(a.renders.glob("groups_*.npz")) if not (a.out / f.name).exists()]
    start, seen = time.time(), 0
    with ThreadPoolExecutor(1) as pool:  # one file ahead, so the GPU does not wait
        ahead = pool.submit(read, files[0]) if files else None
        for n, f in enumerate(files):
            groups, x = ahead.result()
            ahead = pool.submit(read, files[n + 1]) if n + 1 < len(files) else None
            z, h = score(nets, ridge, x)
            part = a.out / (f.name + ".part")
            with open(part, "wb") as fh:
                np.savez(fh, groups=groups, logits=z, features=h[:, :, 0],
                         radial=radial_light(x[:, :, 2]))
            part.replace(a.out / f.name)
            seen += z[..., 0, 0].size
            print(f"{f.name} {len(groups)} groups, {seen} images, {time.time() - start:.0f} s",
                  flush=True)


if __name__ == "__main__":
    main()
