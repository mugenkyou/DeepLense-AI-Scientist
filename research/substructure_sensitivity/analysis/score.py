"""Score rendered lenses with every architecture. Forward passes only.

Saves raw logits ``(lens, image, input, network, class)`` per render file: two noisy draws and
the noiseless image, for lenses of every vortex length. ``analyse.py`` selects by length. Nothing is
scored when renders are missing or more than ``MAX_FAILED`` of the lenses failed.

Trained networks are refused without ``--protocol-url``, the public comment that holds the frozen
protocol. ``--random`` uses untrained weights and is for dry runs.

    python score.py --renders <dir> --data <root> --out <dir> --device cuda --random
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
from nets import ARMS, SEEDS, Net, Ridge

MAX_FAILED = 0.05  # share of lenses
COMMENT = re.compile(r"https://github\.com/ML4SCI/DeepLense-AI-Scientist/issues/\d+#issuecomment-\d+")


def read(path):
    """``(groups, half-length, (lens, image, input, H, W) float32)`` of the rendered lenses."""
    with np.load(path) as f:
        info = [i for i in json.loads(str(f["info"])) if not i["error"]]
        length = np.array([i["half_length"] for i in info])
        clean = f["models"] * f["exposure"][:, None, None, None].astype(np.float32)
        x = np.concatenate([f["counts"].astype(np.float32), clean[:, :, None]], 2)
        return f["groups"], length, x


def failed_lenses(renders, expected):
    """Lenses that failed to render. Refuses incomplete renders and too many failures."""
    info = []
    for path in sorted(renders.glob("groups_*.npz")):
        with np.load(path) as f:
            info += json.loads(str(f["info"]))
    if sorted(i["group"] for i in info) != list(range(expected)):
        raise SystemExit(f"{renders}: not exactly the {expected} requested lenses")
    failed = [{"group": i["group"], "error": i["error"]} for i in info if i["error"]]
    if len(failed) > MAX_FAILED * expected:
        raise SystemExit(f"{len(failed)} of {expected} lenses failed to render: the study stops")
    return failed


def git(*arguments):
    return subprocess.run(["git", *arguments], cwd=Path(__file__).parent, capture_output=True,
                          text=True, check=True).stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    kind = p.add_mutually_exclusive_group(required=True)
    kind.add_argument("--random", action="store_true")
    kind.add_argument("--protocol-url")
    a = p.parse_args()
    if not a.random and not COMMENT.fullmatch(a.protocol_url):
        p.error("--protocol-url must be the GitHub issue comment that holds the frozen protocol")
    render = json.loads((a.renders / "render.json").read_text())
    failed = failed_lenses(a.renders, render["groups"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "score.json").write_text(json.dumps(
        {"trained": not a.random, "protocol_url": a.protocol_url, "device": a.device,
         "networks": [[arm, s] for arm in ARMS for s in SEEDS] + [["ridge", None]],
         "commit": git("rev-parse", "HEAD"),
         "uncommitted": git("status", "--porcelain", "--untracked-files=no"),
         "torch": torch.__version__, "numpy": np.__version__,
         "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
         "failed_lenses": failed, "render": render},
        indent=1) + "\n", newline="\n")
    ridge = Ridge(a.data)
    nets = [Net(a.data, arm, s, a.device, random=a.random) for arm in ARMS for s in SEEDS]
    for f in sorted(a.renders.glob("groups_*.npz")):
        if (a.out / f.name).exists():
            continue
        groups, length, x = read(f)
        if not len(groups):
            continue
        flat = x.reshape(-1, *x.shape[-2:])
        z = np.stack([n.logits(flat) for n in nets] + [ridge.logits(flat)], 1)
        if not np.isfinite(z).all():
            raise SystemExit(f"{f.name}: non-finite logits")
        part = (a.out / f.name).with_suffix(".part")
        with open(part, "wb") as fh:
            np.savez(fh, groups=groups, half_length=length,
                     logits=z.reshape(*x.shape[:3], *z.shape[1:]).astype(np.float32))
        part.replace(a.out / f.name)
        print(f.name, len(groups), "lenses", flush=True)


if __name__ == "__main__":
    main()
