"""Apply the decision rules of ``PROTOCOL.md`` to saved logits.

    python analyse.py <scores dir> <out.json>
"""

import json
import sys
from pathlib import Path

import numpy as np
from crossed import holm, summarise
from nets import CONFIRMATORY, log_odds
from render_names import IMAGES

MARGIN = 0.1  # logits, the limit of Phase 4
SHARE = 0.15  # the same limit as a share of the vortex response, about 0.1 / 0.689 in Phase 4
AT = {k: i for i, k in enumerate(IMAGES)}


def contrasts(v):
    """``v``: (lens, image, network) scores. Tables of (network, lens)."""
    real, smear, twin = (v[:, AT[k]].T for k in ("real", "smear", "twin"))
    return {"arrangement": real - smear, "vortex": real - twin}


def summarise_arm(v):
    c = contrasts(v)
    out = {k: summarise(d, MARGIN) for k, d in c.items()}
    # |arrangement| < SHARE * vortex, as two linear contrasts, so no ratio has to be formed.
    above = summarise(c["arrangement"] + SHARE * c["vortex"])
    below = summarise(c["arrangement"] - SHARE * c["vortex"])
    out["relative"] = {"p_within_share": max(_p_positive(above), 1 - _p_positive(below)),
                       "share_of_vortex": out["arrangement"]["mean"] / out["vortex"]["mean"]
                       if out["vortex"]["mean"] else None}
    return out


def _p_positive(s):
    """One-sided p-value of H0: mean <= 0."""
    return s["p_differs"] / 2 if s["mean"] > 0 else 1 - s["p_differs"] / 2


def decide(arms):
    """One verdict per confirmatory architecture. Holm runs over all of them, assessable or not."""
    names = list(arms)
    adjusted = {k: dict(zip(names, holm([f(arms[n]) for n in names]))) for k, f in {
        "within_margin": lambda s: s["arrangement"]["p_within_margin"],
        "within_share": lambda s: s["relative"]["p_within_share"],
        "differs": lambda s: s["arrangement"]["p_differs"]}.items()}
    out = {}
    for n in names:
        s = arms[n]["arrangement"]
        absolute, relative = (adjusted[k][n] < 0.05 for k in ("within_margin", "within_share"))
        if arms[n]["vortex"]["ci95"][0] <= 0:
            verdict = "not assessable: no response to the vortex beyond an equal ring"
        elif absolute and relative:
            verdict = "no meaningful arrangement effect"
        elif adjusted["differs"][n] < 0.05 and abs(s["mean"]) >= MARGIN and not relative:
            verdict = "arrangement effect: real scores " + ("higher" if s["mean"] > 0 else "lower")
        elif relative:
            verdict = "small against the vortex response, but not shown to be within 0.1 logits"
        elif absolute:
            verdict = "within 0.1 logits, but not small against a weak vortex response"
        else:
            verdict = "inconclusive"
        out[n] = {"verdict": verdict, **{f"holm_{k}": adjusted[k][n] for k in adjusted}}
    return out


def main():
    scores, target = map(Path, sys.argv[1:3])
    meta = json.loads((scores / "score.json").read_text())
    parts = [np.load(f) for f in sorted(scores.glob("groups_*.npz"))]
    z = np.concatenate([p["logits"] for p in parts]).astype(float)
    names = [n[0] for n in meta["networks"]]
    noisy, clean = log_odds(z[:, :, :2]).mean(2), log_odds(z[:, :, 2])
    columns = {arm: [i for i, n in enumerate(names) if n == arm] for arm in dict.fromkeys(names)}
    arms = {a: summarise_arm(noisy[..., c]) for a, c in columns.items() if a != "ridge"}
    ridge = {k: {"mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                 "se": float(d.std(ddof=1) / d.size**0.5)}
             for k, d in contrasts(noisy[..., columns["ridge"]]).items()}
    out = {"trained": meta["trained"], "protocol_url": meta["protocol_url"], "n_lenses": len(z),
           "margin": MARGIN, "share": SHARE,
           "decisions": decide({a: arms[a] for a in CONFIRMATORY}), "arms": arms, "ridge": ridge,
           "noiseless": {a: summarise_arm(clean[..., c]) for a, c in columns.items()
                         if a != "ridge"}}
    target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    for a, s in arms.items():
        d = s["arrangement"]
        print(f"{a:26}{d['mean']:8.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]",
              out["decisions"].get(a, {}).get("verdict", "descriptive"))


if __name__ == "__main__":
    main()
