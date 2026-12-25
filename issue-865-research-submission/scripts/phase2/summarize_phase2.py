"""Aggregate Phase 2 into ``summary.json`` and ``headline.csv``, and apply the decision rules.

    python issue_865_phase2/scripts/summarize_phase2.py --out issue_865_phase2/results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from phase2 import FOOTPRINTS, PAIRS

from common import SEEDS, SUBS, read_csv, spearman, write_csv, write_json
from summarize import seed_ci, stats

KINDS = {"trained": SEEDS, "random": SEEDS, "ridge": (None,), "template": (None,),
         "unit": (None,)}
SCORES = [f"{m}_{k}" for k in FOOTPRINTS for m in (
    "radial_enrichment", "bright_enrichment", "counts_enrichment", "enrichment", "attr_share",
    "input_share", "positive_share", "negative_share", "signed_sum", "signed_outside")] + [
    "control_attr_share", "control_radial_enrichment", "control_signed_sum", "total",
    "rho_with_blank_map"]
MAIN = "radial_enrichment_f50"


def above(s, null=0.0):
    """Both 95% intervals above ``null``."""
    return bool(s["group_ci95"][0] > null and s["seed_ci95"][0] > null)


def tables(rows, unit_keys):
    """``get(model, class, signal, extra, column) -> (seeds, groups)`` array."""
    index = {}
    for r in rows:
        key = (r["model"], r["seed"], r["group"], r["class"], r["signal"],
               *(r[k] for k in unit_keys))
        if key in index:
            raise SystemExit(f"duplicate row {key}")
        index[key] = r
    groups = sorted({r["group"] for r in rows})

    def get(model, c, s, extra, column):
        return np.array([[index[model, seed, g, c, s, *extra][column] for g in groups]
                         for seed in KINDS[model]], float)
    return get, groups


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    scores, patches = (read_csv(a.out / f) for f in ("map_scores.csv", "patch_effects.csv"))
    get, groups = tables(scores, ("baseline",))
    patch, patch_groups = tables(patches, ("draw",))
    undefined = sum(r[k] is None for r in scores for k in SCORES if k != "rho_with_blank_map")
    out = {"n_groups_maps": len(groups), "n_groups_patches": len(patch_groups),
           "undefined_scores": undefined, "maps": {}, "contrasts": {}, "patches": {},
           "effect_link": {}, "completeness": {}, "decisions": {}}
    draws = sorted({r["draw"] for r in patches})
    headline = []

    for c, s, *_ in PAIRS:
        name = f"{c}_{s}"
        bases = ("blank", "twin", "held", "noise") + (
            ("blank_difference",) if s == "ring_matched" else ())
        maps = out["maps"][name] = {}
        for b in bases:
            for m in KINDS:
                if b == "blank_difference" and m not in ("trained", "random"):
                    continue
                cell = maps.setdefault(b, {})[m] = {}
                for k in SCORES:
                    t = get(m, c, s, (b,), k)
                    if not np.isnan(t).any():
                        cell[k] = stats(t)
                v = cell[MAIN]
                headline.append({"class": c, "signal": s, "baseline": b, "model": m,
                                 "mean": v["mean"], "median": v["median"], "sd": v["group_sd"],
                                 "group_lo": v["group_ci95"][0], "group_hi": v["group_ci95"][1],
                                 "seed_lo": v.get("seed_ci95", ["", ""])[0],
                                 "seed_hi": v.get("seed_ci95", ["", ""])[1],
                                 **{f"seed{i}": x for i, x in
                                    enumerate(v.get("per_seed", [""] * 5))}})
        con = out["contrasts"][name] = {}
        for k in [f"{m}_{f}" for f in FOOTPRINTS
                  for m in ("radial_enrichment", "bright_enrichment")]:
            t = {(m, b): get(m, c, s, (b,), k) for m in ("trained", "random") for b in bases}
            con[k] = {
                **{f"trained_minus_random_{b}": stats(t["trained", b] - t["random", b])
                   for b in bases},
                **{f"{m}_twin_minus_blank": stats(t[m, "twin"] - t[m, "blank"])
                   for m in ("trained", "random")},
                "difference_in_differences": stats(
                    t["trained", "twin"] - t["trained", "blank"]
                    - t["random", "twin"] + t["random", "blank"]),
                "trained_twin_minus_noise": stats(t["trained", "twin"] - t["trained", "noise"])}
        pat = out["patches"][name] = {}
        for m in ("trained", "random", "ridge"):
            e = {k: np.mean([patch(m, c, s, (d,), k) for d in draws], 0)
                 for k in ("full", "footprint", "control", "outside", "clumpy", "ring_only")}
            e["footprint_minus_control"] = e["footprint"] - e["control"]
            e["angular"] = e["clumpy"] - e["ring_only"]
            pat[m] = {k: stats(v) for k, v in e.items()}
        pick = [patch_groups.index(g) for g in groups]
        link = out["effect_link"][name] = {}
        effect = patch("trained", c, s, (0.0,), "footprint")[:, pick]
        ang = np.abs(patch("trained", c, s, (0.0,), "clumpy")
                     - patch("trained", c, s, (0.0,), "ring_only"))[:, pick]
        for label, x, y in (
                ("signed_twin_ig_vs_footprint_patch",
                 get("trained", c, s, ("twin",), "signed_sum_f50"), effect),
                ("signed_blank_ig_vs_footprint_patch",
                 get("trained", c, s, ("blank",), "signed_sum_f50"), effect),
                ("twin_score_vs_abs_angular_effect", get("trained", c, s, ("twin",), MAIN), ang)):
            rho = [spearman(u, v) for u, v in zip(x, y)]
            link[label] = {"rho_by_seed": rho, "mean": float(np.mean(rho)),
                           "seed_ci95": [float(v) for v in seed_ci(rho)]}
        twin, noise = maps["twin"]["trained"][MAIN], con[MAIN]
        rnd = maps["twin"]["random"][MAIN]["mean"]
        d = out["decisions"][name] = {
            "1a_above_radial_only": above(twin, 1.0),
            "1b_above_random": above(noise["trained_minus_random_twin"]),
            "3_every_seed": all(v > 1 and v > rnd for v in twin["per_seed"]),
            "5a_footprint_patch_beats_control": above(pat["trained"]["footprint_minus_control"]),
            "5b_angular_effect": above(pat["trained"]["angular"]),
            "6_rises_more_than_random": above(noise["difference_in_differences"])}
        d["1_localised"] = d["1a_above_radial_only"] and d["1b_above_random"]
        d["6_blank_was_masking"] = d["1_localised"] and d["6_rises_more_than_random"]

    for s in ("nominal", "ring_matched"):
        t = {c: get("trained", c, s, ("twin",), MAIN) for c in SUBS}
        out["contrasts"][f"axion_minus_cdm_{s}"] = stats(t["axion"] - t["cdm"])
    for m in ("trained", "random"):
        for b in ("blank", "twin", "held", "noise"):
            r = [x for x in scores if x["model"] == m and x["baseline"] == b]
            gap = np.array([abs(x["completeness_gap"]) for x in r])
            rel = gap / np.array([x["abs_total"] for x in r])
            out["completeness"][f"{m}_{b}"] = {
                "n": len(r), "median": float(np.median(gap)), "p95": float(np.quantile(gap, 0.95)),
                "max": float(gap.max()), "median_over_abs_total": float(np.median(rel)),
                "max_over_abs_total": float(rel.max()),
                "median_abs_effect": float(np.median([abs(x["total"]) for x in r])),
                "max_by_seed": [float(max(abs(x["completeness_gap"]) for x in r
                                          if x["seed"] == s)) for s in SEEDS]}
    props = read_csv(a.out / "pair_properties.csv")
    out["pairs"] = {f"{c}_{s}": {
        k: {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}
        for k in list(props[0])[3:]
        for v in [[r[k] for r in props if (r["class"], r["signal"]) == (c, s)]]}
        for c, s, *_ in PAIRS}
    write_json(a.out / "summary.json", out)
    write_csv(a.out / "headline.csv", headline)
    for k, v in out["decisions"].items():
        print(k, v)


if __name__ == "__main__":
    main()
