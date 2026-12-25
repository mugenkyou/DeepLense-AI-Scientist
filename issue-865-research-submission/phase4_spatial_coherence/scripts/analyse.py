"""Aggregate the Phase 4 scores and apply the frozen decision rules.

The unit is the lens. Noise draws, and realisations of a random arm, are averaged within a
lens first. Two uncertainties are given separately, as in Phases 1 to 3: ``group_ci95``
resamples lenses with the five CNNs fixed, ``seed_ci95`` is a Student-t interval over the
five CNNs with the lenses fixed. ``combined_ci95`` adds both variances and uses the t value
for 4 degrees of freedom. The five CNNs score the same lenses, so they are never pooled.

    python analyse.py --renders <dir> --scores <dir> --out ../results
        [--renders-ss3 <dir> --scores-ss3 <dir>]
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(PACKAGE.parent / "src"),
                str(PACKAGE / "scripts" / "phase1")]

from arms import IMAGES, K  # noqa: E402
from common import SEEDS, auc, write_csv, write_json  # noqa: E402
from summarize import stats  # noqa: E402

MIN_LENGTH = 0.5  # arcsec; lenses whose vortex is long enough for angles to matter
SMALLEST = 0.1  # logits; smallest effect of interest
T4 = 2.776445
AT = {k: i for i, k in enumerate(IMAGES)}
REARR, ROT = [f"rearr{k}" for k in range(K)], [f"rot{k}" for k in range(K)]
#: name: (images averaged, images averaged and subtracted). Changes relative to the original.
CONTRASTS = {
    "rearranged": (REARR, ["orig"]),
    "dispersed": (["disp"], ["orig"]),
    "independent": (["iid"], ["orig"]),
    "smeared": (["smear"], ["orig"]),
    "wedge30": (["wedge30"], ["orig"]),
    "wedge60": (["wedge60"], ["orig"]),
    "rotated": (ROT, ["orig"]),
    "no_substructure": (["twin"], ["orig"]),
    "fine_removed": (["quad"], ["orig"]),
    "quadrupole_removed": (["smear"], ["quad"]),
    "graininess": (["disp"], ["smear"]),
    **{f"rearranged_{k}": ([r], ["orig"]) for k, r in enumerate(REARR)},
    "cdm_rearranged": (["cdm_rearr"], ["cdm_orig"]),
    "cdm_aligned": (["cdm_line"], ["cdm_orig"]),
    "rm_rearranged": ([f"rm_{r}" for r in REARR], ["rm_orig"]),
    "rm_dispersed": (["rm_disp"], ["rm_orig"]),
    "rm_smeared": (["rm_smear"], ["rm_orig"]),
    "rm_no_substructure": (["no_sub"], ["rm_orig"]),
}
METRICS = {  # of logits (..., class) in the order no_sub, cdm, axion
    "log_odds": lambda z: z[..., 2] - np.logaddexp(z[..., 0], z[..., 1]),
    "axion_logit": lambda z: z[..., 2],
    "axion_minus_no_sub": lambda z: z[..., 2] - z[..., 0],
    "axion_minus_cdm": lambda z: z[..., 2] - z[..., 1],
    "probability": lambda z: 1 / (1 + np.exp(np.logaddexp(z[..., 0], z[..., 1]) - z[..., 2])),
}
INPUTS = {"noisy": slice(0, 2), "noiseless": slice(2, 3)}


def table(f, contrast, inputs="noisy"):
    """``(models, groups)`` change of a metric ``f`` of shape (group, image, input, model)."""
    v = f[:, :, INPUTS[inputs]].mean(2)
    plus, minus = CONTRASTS[contrast]
    return (v[:, [AT[k] for k in plus]].mean(1) - v[:, [AT[k] for k in minus]].mean(1)).T


def describe(t):
    s = stats(t)
    if len(t) > 1:
        half = T4 * np.sqrt(np.var(t.mean(1), ddof=1) / len(t)
                            + np.var(t.mean(0), ddof=1) / t.shape[1])
        s["combined_ci95"] = [s["mean"] - half, s["mean"] + half]
    s["effect_size_dz"] = s["mean"] / s["group_sd"] if s["group_sd"] else 0.0
    s["share_of_groups_negative"] = float((t.mean(0) < 0).mean())
    return s


def excludes_zero(s):
    lo, hi = zip(s["group_ci95"], s["seed_ci95"])
    return min(lo) > 0 or max(hi) < 0


def verdict(s):
    lo, hi = zip(s["group_ci95"], s["seed_ci95"])
    if excludes_zero(s):
        return "effect" if abs(s["mean"]) >= SMALLEST else "small effect"
    return "no meaningful effect" if min(lo) > -SMALLEST and max(hi) < SMALLEST \
        else "inconclusive"


def decide(noisy, noiseless, raw, ss3=None):
    """The frozen rules. Arguments map contrast names to ``describe`` output (long vortices)."""
    main = noisy["rearranged"]
    sign = np.sign(main["mean"])
    checks = {k: noisy[k] for k in ("dispersed", "independent", "smeared")}
    checks |= {"noiseless": noiseless["rearranged"], "raw_axion_logit": raw["rearranged"]}
    same = {k: bool(excludes_zero(s) and np.sign(s["mean"]) == sign) for k, s in checks.items()}
    if ss3 is not None:
        same["supersampled_same_sign"] = bool(np.sign(ss3["mean"]) == sign)
    out = {"primary": verdict(main), "same_sign_in": same, "robust": all(same.values()),
           "fine_structure": verdict(noisy["fine_removed"]),
           "quadrupole": verdict(noisy["quadrupole_removed"])}
    if out["primary"] in ("no meaningful effect", "small effect"):
        answer = "no: disrupting the arrangement does not change predictions meaningfully"
    elif out["primary"] == "inconclusive" or not out["robust"]:
        answer = "inconclusive"
    elif main["mean"] > 0:
        answer = "predictions change, but away from what recognising the vortex would give"
    elif out["fine_structure"] == "effect" and noisy["fine_removed"]["mean"] < 0:
        answer = "yes, beyond the quadrupole"
    else:
        answer = "only through the quadrupole, a low-order lensing property"
    return out | {"answer": answer}


def shared_square(f, plus, minus):
    """Per group, the squared change that CNNs and noise draws agree on.

    Products of two different CNNs on two different noise draws, so neither seed noise nor
    pixel noise adds to the size. Realisations are kept apart: averaging them would shrink it.
    """
    out = []
    for p in plus:
        d = f[:, AT[p], :2] - f[:, AT[minus], :2]  # (group, draw, seed)
        out.append(np.mean([d[:, 0, i] * d[:, 1, j] for i, j in
                            permutations(range(d.shape[2]), 2)], 0))
    return np.mean(out, 0)


def root(x):
    return float(np.sign(x) * np.sqrt(abs(x)))


def sizes(f, snr, keep):
    """Typical per-lens response, and the response per unit image change (S/N)."""
    n = int(keep.sum())
    pick = np.random.default_rng(0).integers(0, n, (2000, n))
    out, boot = {}, {}
    for name, images in (("rearranged", REARR), ("rotated", ROT), ("smeared", ["smear"]),
                         ("no_substructure", ["twin"])):
        a = shared_square(f, images, "orig")[keep]
        s = np.mean([snr[keep][:, AT[k]] ** 2 for k in images], 0)
        boot[name] = a[pick].mean(1), a[pick].mean(1) / s[pick].mean(1)
        out[name] = {"size": root(a.mean()), "rms_snr": root(s.mean()),
                     "size_ci95": [root(q) for q in np.quantile(boot[name][0], [0.025, 0.975])],
                     "size_per_snr": root(a.mean() / s.mean())}
    for i, key in enumerate(("size", "size_per_snr")):
        ratio = boot["rearranged"][i] / boot["rotated"][i]
        out[f"rearranged_over_rotated_{key}"] = {
            "value": out["rearranged"][key] / out["rotated"][key],
            "ci95": [root(q) for q in np.quantile(ratio, [0.025, 0.975])]}
    return out


def cross_validated_r2(x, y, penalty=10.0, folds=5):
    """R2 of a ridge regression on held-out lenses."""
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    fold, guess = np.arange(len(y)) % folds, np.zeros(len(y))
    for k in range(folds):
        a, b = fold != k, fold == k
        m = y[a].mean()
        w = np.linalg.solve(x[a].T @ x[a] + penalty * np.eye(x.shape[1]), x[a].T @ (y[a] - m))
        guess[b] = m + x[b] @ w
    return float(1 - ((y - guess) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def out_of_distribution(features, keep):
    """Mahalanobis distance of each arm to the nearest training class, in feature space.

    Classes and covariance come from even groups' ``no_sub``, ``cdm_orig`` and ``orig``;
    distances are measured on odd groups. A share of 0.05 beyond the original's own 95th
    percentile means the arm looks as ordinary as the original does.
    """
    even = np.arange(len(features)) % 2 == 0
    test = ~even & keep
    names = [k for k in IMAGES if not k.startswith("rm_")]
    out = {k: {"distance_ratio": [], "share_beyond_95": []} for k in names}
    for s in range(features.shape[2]):
        h = features[:, :, s].astype(float)
        fit = [h[even, AT[c]] for c in ("no_sub", "cdm_orig", "orig")]
        mean = [v.mean(0) for v in fit]
        cov = sum(np.cov(v.T) for v in fit) / 3
        inv = np.linalg.inv(cov + 1e-3 * np.trace(cov) / len(cov) * np.eye(len(cov)))

        def distance(v, mean=mean, inv=inv):
            return np.sqrt(np.min([np.einsum("ij,jk,ik->i", v - m, inv, v - m)
                                   for m in mean], 0))
        ref = distance(h[test, AT["orig"]])
        for k in names:
            d = distance(h[test, AT[k]])
            out[k]["distance_ratio"].append(float(np.median(d) / np.median(ref)))
            out[k]["share_beyond_95"].append(float((d > np.quantile(ref, 0.95)).mean()))
    return {k: {a: float(np.mean(b)) for a, b in v.items()} for k, v in out.items()}


def predictions(z, keep):
    """Class shares, flips from the paired original, and agreement between CNNs."""
    c = z[keep][:, :, :2, :len(SEEDS)].argmax(-1)  # (group, image, draw, seed)
    out = {}
    for k in IMAGES:
        ref = "cdm_orig" if k.startswith("cdm") else "rm_orig" if k.startswith("rm_") else "orig"
        v = c[:, AT[k]]
        pairs = [(v[..., i] == v[..., j]).mean() for i, j in permutations(SEEDS, 2) if i < j]
        out[k] = {"share_no_sub": float((v == 0).mean()), "share_cdm": float((v == 1).mean()),
                  "share_axion": float((v == 2).mean()),
                  "axion_per_seed": [float((v[..., s] == 2).mean()) for s in SEEDS],
                  "changed_from_original": float((v != c[:, AT[ref]]).mean()),
                  "seed_pair_agreement": float(np.mean(pairs))}
    return out


def load(renders, scores):
    info, checks, parts = [], [], []
    for f in sorted(Path(renders).glob("groups_*.npz")):
        with np.load(f) as z:
            info += json.loads(str(z["info"]))
            checks += json.loads(str(z["checks"]))
        with np.load(Path(scores) / f.name) as z:
            parts.append({k: z[k] for k in z.files})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    ok, failed = [i for i in info if not i["error"]], [i for i in info if i["error"]]
    if list(data["groups"]) != [i["group"] for i in ok]:
        raise SystemExit("scored groups differ from rendered groups")
    if len(failed) > 0.05 * len(info):
        raise SystemExit("more than 5% of the renders failed: the protocol stops here")
    return data, ok, failed, checks


def physics(checks, keep_groups):
    """Worst invariant error and typical geometry of each arm, long vortices only for the latter."""
    out = {}
    for k in IMAGES:
        rows = [c for c in checks if c["image"] == k]
        long = [c for c in rows if c["group"] in keep_groups]
        out[k] = {"median_snr_vs_original": float(np.median([c["snr_vs_original"] for c in long])),
                  "mean_flux": float(np.mean([c["flux"] for c in long])),
                  "mean_peak": float(np.mean([c["peak"] for c in long]))}
        if "mass" in rows[0]:
            for e in ("err_radius", "err_enclosed"):
                out[k][f"max_{e}"] = max(c[e] for c in rows)
            for e in ("centroid", "order1", "order2", "order4", "quadrupole"):
                out[k][f"mean_{e}"] = float(np.mean([c[e] for c in long]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--renders-ss3", type=Path)
    p.add_argument("--scores-ss3", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data, info, failed, checks = load(a.renders, a.scores)
    z = data["logits"].astype(float)
    length = np.array([i["half_length"] for i in info])
    long = length >= MIN_LENGTH
    snr = np.array([c["snr_vs_original"] for c in checks]).reshape(len(info), len(IMAGES))
    values = {m: f(z) for m, f in METRICS.items()}
    cnn, ridge = slice(0, len(SEEDS)), slice(len(SEEDS), None)

    def summary(metric, inputs, keep, who=cnn):
        return {c: describe(table(values[metric], c, inputs)[who][:, keep]) for c in CONTRASTS}

    out = {"n_groups": len(info), "n_long": int(long.sum()), "failed_groups": failed,
           "min_length_arcsec": MIN_LENGTH, "smallest_effect": SMALLEST,
           "long": {f"{m}/{i}": summary(m, i, long) for m in METRICS for i in INPUTS},
           "all_lenses": {"log_odds/noisy": summary("log_odds", "noisy", np.ones_like(long))},
           "short": {"log_odds/noisy": summary("log_odds", "noisy", ~long)},
           "ridge_long": {"log_odds/noisy": summary("log_odds", "noisy", long, ridge)}}
    ss3 = None
    if a.renders_ss3:
        d3, i3, f3, _ = load(a.renders_ss3, a.scores_ss3)
        n = len(i3)
        if f3 or [i["group"] for i in i3] != [i["group"] for i in info[:n]]:
            raise SystemExit("supersampled groups do not match")
        v3 = METRICS["log_odds"](d3["logits"].astype(float))
        names = ("rearranged", "dispersed", "smeared", "fine_removed", "no_substructure")
        fine = {c: table(v3, c)[cnn][:, long[:n]] for c in names}
        std = {c: table(values["log_odds"], c)[cnn][:, :n][:, long[:n]] for c in names}
        out["supersampled"] = {c: {"ss3": describe(fine[c]), "ss1_same_lenses": describe(std[c]),
                                   "ss3_minus_ss1": describe(fine[c] - std[c])} for c in names}
        ss3 = out["supersampled"]["rearranged"]["ss3"]
    noisy = out["long"]["log_odds/noisy"]
    out["decisions"] = decide(noisy, out["long"]["log_odds/noiseless"],
                              out["long"]["axion_logit/noisy"], ss3)

    whole = noisy["no_substructure"]["mean"]
    out["share_of_substructure_effect"] = {
        c: noisy[c]["mean"] / whole for c in ("rearranged", "dispersed", "smeared",
                                              "fine_removed", "quadrupole_removed")}
    f = values["log_odds"][..., cnn]
    out["per_lens_size"] = sizes(f, snr, long)
    rearr = table(values["log_odds"], "rearranged")[cnn]
    rot = table(values["log_odds"], "rotated")[cnn]
    angle = np.array([i["angle"] for i in info])
    away = np.degrees(np.minimum(angle, np.pi - angle))  # from the host and shear axis
    out["by_length"] = [
        {"from": lo, "to": hi, "n": int(m.sum()), "median_snr": float(np.median(
            snr[m][:, [AT[k] for k in REARR]])), "rearranged": describe(rearr[:, m]),
         "rotated": describe(rot[:, m])}
        for lo, hi in ((0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 1.8),
                       (1.8, 4)) for m in [(length >= lo) & (length < hi)]]
    out["by_angle_from_shear_axis"] = [
        {"from": lo, "to": lo + 30, "n": int(m.sum()), "rearranged": describe(rearr[:, m])}
        for lo in (0, 30, 60) for m in [long & (away >= lo) & (away < lo + 30.001)]]

    one = {k: table(values["log_odds"], k)[cnn].mean(0)[long]
           for k in ("rearranged_0", "smeared", "no_substructure")}
    light = data["radial"][long]
    out["held_out_r2_from_radial_light"] = {
        k: cross_validated_r2(light[:, AT[i]] - light[:, AT["orig"]], one[k])
        for k, i in (("rearranged_0", "rearr0"), ("smeared", "smear"),
                     ("no_substructure", "twin"))}
    draw = f[long][:, :, 0]
    out["discrimination"] = {k: {
        "auc_original_above": float(np.mean([auc(draw[:, AT["orig"], s], draw[:, AT[k], s])
                                             for s in SEEDS])),
        "paired_original_above": float((draw[:, AT["orig"]] > draw[:, AT[k]]).mean()),
        "median_snr": float(np.median(snr[long][:, AT[k]]))}
        for k in ("rearr0", "rot0", "disp", "smear", "twin")}
    out["predictions_long"] = predictions(z, long)
    out["predictions_all"] = predictions(z, np.ones_like(long))
    out["out_of_distribution"] = out_of_distribution(data["features"], long)
    out["physics"] = physics(checks, {i["group"] for i, m in zip(info, long) if m})

    a.out.mkdir(parents=True, exist_ok=True)
    write_json(a.out / "summary.json", out)
    write_csv(a.out / "groups.csv", info)
    with open(a.out / "raw_logits.npz", "wb") as fh:
        np.savez_compressed(fh, logits=data["logits"], groups=data["groups"],
                            images=np.array(IMAGES), inputs=np.array(["draw0", "draw1", "noiseless"]),
                            models=np.array([f"seed{s}" for s in SEEDS] + ["ridge"]),
                            classes=np.array(["no_sub", "cdm", "axion"]), snr_vs_original=snr)
    names = list(CONTRASTS)
    per = {c: table(values["log_odds"], c)[cnn] for c in names}
    raw = table(values["axion_logit"], "rearranged")[cnn]
    write_csv(a.out / "per_lens.csv", [
        {"group": i["group"], "half_length": i["half_length"], "long": int(long[n]),
         "snr_rearranged": float(snr[n, [AT[k] for k in REARR]].mean()),
         "log_odds_original": float(values["log_odds"][n, AT["orig"], :2, cnn].mean()),
         **{c: float(per[c][:, n].mean()) for c in names},
         **{f"rearranged_seed{s}": float(per["rearranged"][s, n]) for s in SEEDS},
         "rearranged_axion_logit": float(raw[:, n].mean())} for n, i in enumerate(info)])
    write_csv(a.out / "per_seed.csv", [
        {"metric": m, "seed": s, **{c: float(table(values[m], c)[s, long].mean()) for c in names}}
        for m in METRICS for s in SEEDS])
    print(json.dumps(out["decisions"], indent=1))
    for c in names:
        s = noisy[c]
        print(f"{c:20}{s['mean']:8.3f}{s['median']:8.3f}", np.round(s["group_ci95"], 3),
              np.round(s["seed_ci95"], 3), np.round(s["per_seed"], 3))


if __name__ == "__main__":
    main()
