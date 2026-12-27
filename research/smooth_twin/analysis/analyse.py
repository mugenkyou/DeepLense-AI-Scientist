"""Apply the decision rule of ``PROTOCOL.md`` to saved logits.

    python analyse.py <scores dir> <out.json>
    python analyse.py --length-test <scores dir, scored with --min-length 0> <out.json>
"""

import json
import sys
from pathlib import Path

import numpy as np
from crossed import summarise
from scipy.stats import t as student

MARGIN = 0.1
CONTRASTS = {"real_minus_matched": ("real", "matched"), "real_minus_twin": ("real", "twin"),
             "real_minus_smeared": ("real", "smear"), "matched_minus_twin": ("matched", "twin"),
             "smeared_minus_matched": ("smear", "matched")}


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


def reading(s):
    """The primary rule's outcome for one contrast, used to compare the two controls."""
    if s["p_within_margin"] < 0.05:
        return "within the limit"
    if s["p_differs"] < 0.05 and abs(s["mean"]) >= MARGIN:
        return "higher" if s["mean"] > 0 else "lower"
    return "undecided"


def sensitivity(s):
    """Do both controls lead to the same reading? Descriptive: it never changes the verdict."""
    a, b = (reading(s[k]) for k in ("real_minus_matched", "real_minus_smeared"))
    gap = s["smeared_minus_matched"]  # equals (real - matched) - (real - smeared), lens by lens
    return {"real_minus_matched": a, "real_minus_smeared": b,
            "controls": "not assessable" if s["real_minus_twin"]["ci95"][0] <= 0 else "undecided" if "undecided" in (a, b) else "agree" if a == b else "disagree",
            "smeared_minus_matched": {k: gap[k] for k in ("mean", "ci95", "per_network")}}


def length_test(d, length, share=0.15):
    """Is real minus twin for long vortices within ``share`` of its value for short ones?

    ``d`` is networks by lenses. The networks are shared by both groups, the lenses are not. The
    lens variance is added to the spread between networks, which already holds part of it, and only
    the networks give degrees of freedom, so the test is conservative.
    """
    long, short = d[:, length >= 1.8], d[:, length < 0.25]
    if min(long.shape[1], short.shape[1]) < 2:
        raise ValueError("the length test needs long and short vortices")
    out = {"n_long": long.shape[1], "n_short": short.shape[1], "long": float(long.mean()),
           "short": float(short.mean()), "ratio": float(long.mean() / short.mean())}
    if summarise(short)["ci95"][0] <= 0:
        return out | {"verdict": "not assessable: no response to short vortices"}
    p = []
    for sign in (1, -1):  # long + share * short > 0, and share * short - long > 0
        x = sign * long.mean(1) + share * short.mean(1)
        lens = long.mean(0).var(ddof=1) / long.shape[1] + share**2 * short.mean(0).var(ddof=1) / short.shape[1]
        p.append(float(student.sf(x.mean() / np.sqrt(x.var(ddof=1) / len(x) + lens), len(x) - 1)))
    return out | {"p": max(p), "verdict": "confirmed: the response vanishes for long vortices"
                  if max(p) < 0.05 else "not confirmed"}


def main():
    args = sys.argv[1:]
    by_length = "--length-test" in args
    scores, target = map(Path, [a for a in args if a != "--length-test"])
    meta = json.loads((scores / "score.json").read_text())
    files = [np.load(f) for f in sorted(scores.glob("groups_*.npz"))]
    z = np.concatenate([f["logits"] for f in files]).astype(float)
    v = z[..., 2] - np.logaddexp(z[..., 0], z[..., 1])
    at = {k: i for i, k in enumerate(meta["render"]["images"])}
    if by_length:
        if meta["min_length"] != 0:
            raise SystemExit("score with --min-length 0 first")
        d = (v[:, at["real"], :2, :5] - v[:, at["twin"], :2, :5]).mean(1).T
        out = {"trained": meta["trained"], "protocol_url": meta["protocol_url"]} | length_test(
            d, np.concatenate([f["half_length"] for f in files]))
        target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")
        print(out)
        return
    out = {"trained": meta["trained"], "protocol_url": meta["protocol_url"], "n_lenses": len(z)}
    for part, x in (("noisy", v[:, :, :2].mean(2)), ("noiseless", v[:, :, 2])):
        out[part] = {k: summarise((x[:, at[a], :5] - x[:, at[b], :5]).T, MARGIN)
                     | {"ridge_mean": float((x[:, at[a], 5] - x[:, at[b], 5]).mean())}
                     for k, (a, b) in CONTRASTS.items()}
    out["verdict"] = verdict(out["noisy"]["real_minus_matched"], out["noisy"]["real_minus_twin"])
    out["sensitivity"] = sensitivity(out["noisy"])
    target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print(out["verdict"], {k: round(s["mean"], 3) for k, s in out["noisy"].items()})


if __name__ == "__main__":
    main()
