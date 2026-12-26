"""Apply the decision rule of ``PROTOCOL.md`` to saved logits.

    python analyse.py <scores dir> <out.json>
"""

import json
import sys
from pathlib import Path

import numpy as np
from crossed import summarise

MARGIN = 0.1
CONTRASTS = {"real_minus_matched": ("real", "matched"), "real_minus_twin": ("real", "twin"),
             "real_minus_smeared": ("real", "smear"), "matched_minus_twin": ("matched", "twin")}


def verdict(s, vortex):
    """``vortex`` is real minus twin: a network that ignores even that cannot give a null."""
    if vortex["ci95"][0] <= 0:
        return "not assessable: no response to the vortex at all"
    if s["p_within_margin"] < 0.05:
        return "no meaningful response beyond radial light"
    if s["p_differs"] < 0.05 and abs(s["mean"]) >= MARGIN:
        return ("responds to the vortex beyond radial light" if s["mean"] > 0
                else "scores the vortex lower than its matched control")
    return "inconclusive"


def main():
    scores, target = map(Path, sys.argv[1:3])
    meta = json.loads((scores / "score.json").read_text())
    z = np.concatenate([np.load(f)["logits"] for f in sorted(scores.glob("groups_*.npz"))]).astype(float)
    v = z[..., 2] - np.logaddexp(z[..., 0], z[..., 1])
    at = {k: i for i, k in enumerate(meta["render"]["images"])}
    out = {"trained": meta["trained"], "protocol_url": meta["protocol_url"], "n_lenses": len(z)}
    for part, x in (("noisy", v[:, :, :2].mean(2)), ("noiseless", v[:, :, 2])):
        out[part] = {k: summarise((x[:, at[a], :5] - x[:, at[b], :5]).T, MARGIN)
                     | {"ridge_mean": float((x[:, at[a], 5] - x[:, at[b], 5]).mean())}
                     for k, (a, b) in CONTRASTS.items()}
    out["verdict"] = verdict(out["noisy"]["real_minus_matched"], out["noisy"]["real_minus_twin"])
    target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print(out["verdict"], {k: round(s["mean"], 3) for k, s in out["noisy"].items()})


if __name__ == "__main__":
    main()
