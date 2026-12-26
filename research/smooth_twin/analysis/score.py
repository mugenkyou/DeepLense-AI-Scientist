"""Score rendered lenses with the five Phase 3 and 4 networks. Forward passes only.

Saves raw logits ``(lens, image, input, network, class)`` per render file: two noisy draws and
the noiseless image, for lenses whose vortex half-length reaches ``--min-length``.

Trained networks are refused without ``--protocol-url``, the public comment that holds the frozen
protocol. ``--random`` uses untrained weights and is for dry runs.

    python score.py --renders <dir> --data <root> --out <dir> --device cuda --random
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from nets import REFERENCE, SEEDS, Net, Ridge

ARMS = (REFERENCE,)

MIN_LENGTH = 0.5  # arcsec, the limit used in Phase 4
COMMENT = re.compile(r"https://github\.com/ML4SCI/DeepLense-AI-Scientist/issues/\d+#issuecomment-\d+")


def read(path, least=MIN_LENGTH):
    """``(groups, half-length, (lens, image, input, H, W) float32)`` of the long vortices."""
    with np.load(path) as f:
        info = [i for i in json.loads(str(f["info"])) if not i["error"]]
        length = np.array([i["half_length"] for i in info])
        keep = length >= least
        clean = f["models"][keep] * f["exposure"][keep, None, None, None].astype(np.float32)
        x = np.concatenate([f["counts"][keep].astype(np.float32), clean[:, :, None]], 2)
        return f["groups"][keep], length[keep], x


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--min-length", type=float, default=MIN_LENGTH, help="0 for the length test")
    kind = p.add_mutually_exclusive_group(required=True)
    kind.add_argument("--random", action="store_true")
    kind.add_argument("--protocol-url")
    a = p.parse_args()
    if a.protocol_url and not COMMENT.fullmatch(a.protocol_url):
        p.error("--protocol-url must be the GitHub issue comment that holds the frozen protocol")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "score.json").write_text(json.dumps(
        {"trained": not a.random, "protocol_url": a.protocol_url, "device": a.device,
         "networks": [[arm, s] for arm in ARMS for s in SEEDS] + [["ridge", None]],
         "min_length": a.min_length, "render": json.loads((a.renders / "render.json").read_text())},
        indent=1) + "\n", newline="\n")
    ridge = Ridge(a.data)
    nets = [Net(a.data, arm, s, a.device, random=a.random) for arm in ARMS for s in SEEDS]
    for f in sorted(a.renders.glob("groups_*.npz")):
        if (a.out / f.name).exists():
            continue
        groups, length, x = read(f, a.min_length)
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
