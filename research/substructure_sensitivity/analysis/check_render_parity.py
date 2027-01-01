"""Compare renders of Phase 4 lenses made here with the stored Phase 4 arrays (images only).

    python check_render_parity.py <new renders of namespace 866> <stored phase4/main> <out.json>

Fails unless all 20 lenses are bit-identical.
"""

import json
import sys
from pathlib import Path

import numpy as np

STORED = {"no_sub": "no_sub", "twin": "twin", "real": "orig", "smear": "smear"}


def main():
    new, old, out = map(Path, sys.argv[1:4])
    names = json.loads((new / "render.json").read_text())["images"]
    names_old = json.loads((old / "render.json").read_text())["images"]
    result = {"groups": 0, "images": {k: {"model_max_abs": 0.0, "counts_different_pixels": 0}
                                      for k in names}}
    for f in sorted(new.glob("groups_*.npz")):
        with np.load(f) as a, np.load(old / f.name) as b:
            if not np.array_equal(a["groups"], b["groups"]):
                raise SystemExit(f"{f.name}: different groups")
            result["groups"] += len(a["groups"])
            for i, k in enumerate(names):
                j, r = names_old.index(STORED[k]), result["images"][k]
                r["model_max_abs"] = max(r["model_max_abs"], float(
                    np.abs(a["models"][:, i] - b["models"][:, j]).max()))
                r["counts_different_pixels"] += int(
                    (a["counts"][:, i] != b["counts"][:, j]).sum())
    out.write_text(json.dumps(result, indent=1) + "\n", newline="\n")
    print(json.dumps(result, indent=1))
    if result["groups"] != 20 or any(any(r.values()) for r in result["images"].values()):
        raise SystemExit("FAILED: the renders are not 20 bit-identical lenses")


if __name__ == "__main__":
    main()
