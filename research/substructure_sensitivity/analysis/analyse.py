"""Apply the decision rules of ``COMBINED_PROTOCOL.md`` to saved logits.

    python analyse.py <scores dir> <out.json>
"""

import json
import sys
from pathlib import Path

import numpy as np
from crossed import holm, summarise
from nets import CONFIRMATORY, EXPLORATORY, REFERENCE, REPLICATION, log_odds
from render_names import IMAGES
from scipy.stats import t as student

MARGIN = 0.1  # logits, the limit of Phase 4 of #865
SHARE = 0.15  # the same limit as a share of the vortex response, about 0.1 / 0.689 in that phase
MIN_LENGTH = 0.5  # arcsec, half-length of the vortices of Study A
SHORT, LONG = 0.25, 1.8  # arcsec, Study B compares L < SHORT with L >= LONG
BINS = (0, 0.1, 0.25, 0.5, 0.8, 1.2, 1.8, np.inf)  # descriptive table only
BY_LENGTH = CONFIRMATORY + REPLICATION  # arms of the descriptive table
AT = {k: i for i, k in enumerate(IMAGES)}


def contrasts(v):
    """``v``: (lens, image, network) scores. Tables of (network, lens)."""
    real, smear, twin = (v[:, AT[k]].T for k in ("real", "smear", "twin"))
    return {"arrangement": real - smear, "vortex": real - twin, "smeared_minus_twin": smear - twin}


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


def responds(s):
    """The gate of both studies. Written so that an undefined interval (no variance) fails it."""
    return s["ci95"][0] > 0


def decide(arms, family=True):
    """One verdict per arm. ``family``: Holm over all given arms, assessable or not. Otherwise the
    p-values are left as they are, and saved as ``unadjusted_*``."""
    names = list(arms)
    adjust, label = (holm, "holm") if family else (list, "unadjusted")
    adjusted = {k: dict(zip(names, adjust([f(arms[n]) for n in names]))) for k, f in {
        "within_margin": lambda s: s["arrangement"]["p_within_margin"],
        "within_share": lambda s: s["relative"]["p_within_share"],
        "differs": lambda s: s["arrangement"]["p_differs"]}.items()}
    out = {}
    for n in names:
        s, vortex = arms[n]["arrangement"], arms[n]["vortex"]
        absolute, relative = (adjusted[k][n] < 0.05 for k in ("within_margin", "within_share"))
        if not responds(vortex):
            verdict = "not assessable: no positive response to the vortex was established"
        elif absolute and relative:
            verdict = "no meaningful arrangement effect"
        elif (adjusted["differs"][n] < 0.05 and not relative
              and abs(s["mean"]) >= max(MARGIN, SHARE * abs(vortex["mean"]))):
            verdict = "arrangement effect: real scores " + ("higher" if s["mean"] > 0 else "lower")
        elif relative:
            verdict = "small against the vortex response, but not shown to be within 0.1 logits"
        elif absolute:
            verdict = "within 0.1 logits, but not small against a weak vortex response"
        else:
            verdict = "inconclusive"
        out[n] = {"verdict": verdict, **{f"{label}_{k}": adjusted[k][n] for k in adjusted}}
    return out


def answer(confirmatory, replication):
    """The answer to Study A. Exploratory and descriptive arms cannot enter it."""
    def arms(group, *verdicts):
        return [a for a, d in group.items() if d["verdict"].startswith(verdicts)]

    if effect := arms(confirmatory, "arrangement effect"):
        return "does not generalise to both architectures: arrangement effect in " + ", ".join(effect)
    small = arms(confirmatory, "no meaningful", "small against")
    if unclear := [a for a in confirmatory if a not in small]:
        return "open: not settled for " + ", ".join(unclear)
    if effect := arms(replication, "arrangement effect"):
        return "open: arrangement effect in the CNN reference " + ", ".join(effect)
    return "generalises to ResNet and C4"


def length_test(d, length):
    """Is real minus twin for long vortices within ``SHARE`` of its value for short ones, or beyond?

    ``d`` is networks by lenses. The networks are shared by both groups, the lenses are not. The
    lens variance is added to the spread between networks, which already holds part of it, and only
    the networks give degrees of freedom, so the test is conservative.
    """
    long, short = d[:, length >= LONG], d[:, length < SHORT]
    if min(long.shape[1], short.shape[1]) < 2:
        raise ValueError("the length test needs long and short vortices")
    lens = (long.mean(0).var(ddof=1) / long.shape[1]
            + SHARE**2 * short.mean(0).var(ddof=1) / short.shape[1])
    inside, outside = [], []
    for sign in (1, -1):  # long + SHARE * short > 0, and SHARE * short - long > 0
        x = sign * long.mean(1) + SHARE * short.mean(1)
        t = x.mean() / np.sqrt(x.var(ddof=1) / len(x) + lens)
        inside.append(float(student.sf(t, len(x) - 1)))
        outside.append(float(student.cdf(t, len(x) - 1)))  # the mirrored contrast, -x > 0
    out = {"short": summarise(short), "long": summarise(long),
           "ratio": float(long.mean() / short.mean()) if short.mean() else None,
           "p_confirmed": max(inside), "p_above_negative": outside[0], "p_above_positive": outside[1]}
    if not responds(out["short"]):
        verdict = "not assessable: no positive response to short vortices was established"
    elif max(inside) < 0.05:
        verdict = ("confirmed: the response to long vortices is smaller in size than 15% of the "
                   "response to short ones")
    elif min(outside) < 0.05:
        verdict = ("above threshold: the response to long vortices exceeds 15% of the response to "
                   "short ones, and is " + ("negative" if outside[0] < 0.05 else "positive"))
    else:
        verdict = "inconclusive"
    return out | {"verdict": verdict}


def ridge_summary(v):
    return {k: {"mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                "se": float(d.std(ddof=1) / d.size**0.5)} for k, d in contrasts(v).items()}


def by_length(v, length):
    """Descriptive: both contrasts per length bin. No test and no verdict."""
    rows = []
    for lo, hi in zip(BINS, BINS[1:]):
        keep = (length >= lo) & (length < hi)
        row = {"from": lo, "to": hi if np.isfinite(hi) else None, "n_lenses": int(keep.sum())}
        if keep.sum() >= 2:
            c = contrasts(v[keep])
            row |= {k: {x: summarise(c[k])[x] for x in ("mean", "ci95", "per_network")}
                    for k in ("vortex", "arrangement")}
        rows.append(row)
    return rows


def main():
    scores, target = map(Path, sys.argv[1:3])
    meta = json.loads((scores / "score.json").read_text())
    parts = [np.load(f) for f in sorted(scores.glob("groups_*.npz"))]
    z = np.concatenate([p["logits"] for p in parts]).astype(float)
    length = np.concatenate([p["half_length"] for p in parts])
    if len(z) != meta["render"]["groups"] - len(meta["failed_lenses"]):
        raise SystemExit("the scores are incomplete")
    names = [n[0] for n in meta["networks"]]
    noisy, clean = log_odds(z[:, :, :2]).mean(2), log_odds(z[:, :, 2])
    columns = {arm: [i for i, n in enumerate(names) if n == arm] for arm in dict.fromkeys(names)}
    ridge = columns.pop("ridge")

    a = length >= MIN_LENGTH
    arms = {k: summarise_arm(noisy[a][..., c]) for k, c in columns.items()}
    decisions = decide({k: arms[k] for k in CONFIRMATORY})
    replication, exploratory = (decide({k: arms[k] for k in group}, family=False)
                                for group in (REPLICATION, EXPLORATORY))
    study_a = {"n_lenses": int(a.sum()), "margin": MARGIN, "share": SHARE,
               "answer": answer(decisions, replication), "decisions": decisions,
               "replication": replication, "exploratory": exploratory, "arms": arms,
               "ridge": ridge_summary(noisy[a][..., ridge]),
               "noiseless": {k: summarise_arm(clean[a][..., c]) for k, c in columns.items()}}

    v = noisy[..., columns[REFERENCE]]
    groups = {"short": length < SHORT, "long": length >= LONG}
    study_b = length_test(contrasts(v)["vortex"], length) | {
        "real_minus_smeared": {k: summarise(contrasts(v[g])["arrangement"])
                               for k, g in groups.items()},
        "ridge": {k: ridge_summary(noisy[g][..., ridge]) for k, g in groups.items()}}

    out = {k: meta[k] for k in ("trained", "protocol_url", "commit", "uncommitted",
                                "failed_lenses")} | {
        "n_lenses": len(z), "study_a": study_a, "study_b": study_b,
        "descriptive_by_length": {k: by_length(noisy[..., columns[k]], length) for k in BY_LENGTH}}
    target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print("Study A:", study_a["answer"])
    verdicts = decisions | replication | exploratory
    for k, s in arms.items():
        d = s["arrangement"]
        print(f"{k:26}{d['mean']:8.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]",
              verdicts.get(k, {}).get("verdict", "descriptive"))
    print("Study B:", study_b["verdict"])
    for k in groups:
        print(f"{k:26}{study_b[k]['mean']:8.3f} [{study_b[k]['ci95'][0]:.3f}, "
              f"{study_b[k]['ci95'][1]:.3f}]")


if __name__ == "__main__":
    main()
