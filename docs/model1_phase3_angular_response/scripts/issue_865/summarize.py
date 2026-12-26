"""Aggregate every #865 result into ``summary.json`` and the report's figures.

Two uncertainties, never merged: ``group_ci95`` resamples groups with the trained models
fixed, and ``seed_ci95`` is a Student-t interval over the five seeds.

    python scripts/issue_865/summarize.py --work <dir>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import (
    FOOTPRINTS,
    MODELS,
    RESULTS,
    SEEDS,
    SUBS,
    auc,
    group_bootstrap,
    read_csv,
    write_json,
)

from dlens.tools._seed_intervals import seed_interval

DRAWS = (0.0, 1.0, 2.0, 3.0)


def stats(table) -> dict:
    """Summarise a ``(seeds, groups)`` table (one row for a model without seeds)."""
    t = np.atleast_2d(np.asarray(table, float))
    per_group = t.mean(0)
    out = {"n_groups": t.shape[1], "mean": float(t.mean()),
           "median": float(np.median(per_group)), "group_sd": float(per_group.std(ddof=1)),
           "group_ci95": group_bootstrap(per_group),
           "share_of_groups_positive": float((per_group > 0).mean())}
    if len(t) > 1:
        out["per_seed"] = [float(v) for v in t.mean(1)]
        out["seed_ci95"] = [float(v) for v in seed_ci(t.mean(1))]
    return out


def seed_ci(values):
    r = seed_interval([float(v) for v in values])
    return r["ci95"] if isinstance(r, dict) else r


def counterfactuals(rows):
    z = {(r["model"], r["seed"], r["group"], r["image"], r["draw"]):
         np.array([r["z_no_sub"], r["z_cdm"], r["z_axion"]]) for r in rows}
    groups = sorted({k[2] for k in z})
    out = {}
    for model, seeds in (("trained", SEEDS), ("radial_baseline", (None,))):
        def table(c, image, value, draws=DRAWS, model=model, seeds=seeds):
            i = 1 + SUBS.index(c)
            f = {"margin": lambda v: v[i] - v[0],
                 "prob": lambda v: np.exp(v[i] - v.max()) / np.exp(v - v.max()).sum()}[value]
            return np.array([[[f(z[model, s, g, image, d]) for d in draws] for g in groups]
                             for s in seeds])
        for c in SUBS:
            res = out.setdefault(model, {}).setdefault(c, {})
            for value in ("margin",) if model == "radial_baseline" else ("margin", "prob"):
                t = {k: table(c, k if k == "no_sub" else f"{c}_{k}", value)
                     for k in ("no_sub", "nominal", "smooth_twin", "ring_matched")}
                m = {k: v.mean(-1) for k, v in t.items()}
                effects = {"total": m["nominal"] - m["no_sub"],
                           "ring_growth": m["smooth_twin"] - m["no_sub"],
                           "local_nominal": m["nominal"] - m["smooth_twin"],
                           "local_ring_matched": m["ring_matched"] - m["no_sub"]}
                res[value] = {k: stats(v) for k, v in effects.items()}
                res[value]["noise_sd_between_draws"] = float(
                    t["no_sub"].std(-1, ddof=1).mean())
                if value == "margin":
                    res["predicted_share_by_class"] = {
                        image: [float(np.mean([z[model, s, g, image, d].argmax() == k
                                               for s in seeds for g in groups for d in DRAWS]))
                                for k in range(3)]
                        for image in (f"{c}_nominal", f"{c}_smooth_twin",
                                      f"{c}_ring_matched")}
                    other = 1 + SUBS.index("axion" if c == "cdm" else "cdm")
                    res["local_nominal_vs_other_class"] = stats([[np.mean(
                        [(z[model, s, g, f"{c}_nominal", d] - z[model, s, g,
                          f"{c}_smooth_twin", d]) @ (np.eye(3)[1 + SUBS.index(c)] - np.eye(3)[other])
                         for d in DRAWS]) for g in groups] for s in seeds])
                    pairs = {"nominal_vs_no_sub": ("nominal", "no_sub"),
                             "smooth_twin_vs_no_sub": ("smooth_twin", "no_sub"),
                             "nominal_vs_smooth_twin": ("nominal", "smooth_twin"),
                             "ring_matched_vs_no_sub": ("ring_matched", "no_sub")}
                    res["auc_by_seed"] = {k: [auc(a, b) for a, b in zip(t[p], t[q])]
                                          for k, (p, q) in pairs.items()}
        scr = {}
        for image in MODELS:
            if image.endswith("smooth_twin"):
                continue
            c = "cdm" if image == "no_sub" else image.split("_")[0]
            a = np.array([[z[model, s, g, image, 0.0] for g in groups] for s in seeds])
            b = np.array([[z[model, s, g, image, "scrambled"] for g in groups] for s in seeds])
            truth = 0 if image == "no_sub" else 1 + SUBS.index(c)
            scr[image] = {
                "accuracy": [float(v) for v in (a.argmax(-1) == truth).mean(1)],
                "accuracy_scrambled": [float(v) for v in (b.argmax(-1) == truth).mean(1)],
                "prediction_changed": float((a.argmax(-1) != b.argmax(-1)).mean()),
                "scrambled_predicted_share": [float((b.argmax(-1) == k).mean())
                                              for k in range(3)],
                "max_abs_score_change": float(np.abs(a - b).max())}
        out[model]["scrambling"] = scr
    return out


def attribution(rows, included):
    index = {(r["model"], r["seed"], r["class"], r["signal"], r["image"], r["target"],
              r["group"]): r for r in rows}
    groups = sorted({r["group"] for r in rows})
    out, undefined = {}, 0
    models = {"trained": SEEDS, "random": SEEDS, "radial_baseline": (None,),
              "angular_template": (None,)}
    metrics = ["ig_over_input_0.25", "ig_over_input_0.5"] + [
        f"{m}_{k}" for k in FOOTPRINTS
        for m in ("radial_enrichment", "enrichment", "positive_share", "attr_share",
                  "input_share")]
    for target in ("contrast", "logit"):
        for c in SUBS:
            for signal in ("ring_matched", "nominal"):
                keep = [g for g in groups if included[signal, c, g]]
                cell = out.setdefault(target, {}).setdefault(c, {}).setdefault(signal, {})
                for model, seeds in models.items():
                    if (model, seeds[0], c, signal, "substructure", target,
                            groups[0]) not in index:
                        continue
                    def table(image, metric, model=model, seeds=seeds):
                        return np.array([[index[model, s, c, signal, image, target, g][metric]
                                          for g in keep] for s in seeds], float)
                    res = cell[model] = {}
                    for metric in metrics:
                        t = table("substructure", metric)
                        undefined += int(np.isnan(t).sum())
                        res[metric] = stats(t)
                        if signal == "ring_matched":
                            res[f"{metric}_minus_sham"] = stats(t - table("sham", metric))
                if "random" in cell:
                    def r_table(m):
                        return np.array([[index[m, s, c, signal, "substructure", target, g]
                                          ["radial_enrichment_f50"] for g in keep]
                                         for s in SEEDS], float)
                    cell["trained_minus_random_radial_enrichment_f50"] = stats(
                        r_table("trained") - r_table("random"))
    out["undefined_values"] = undefined
    gaps = [abs(r["completeness_gap"]) for r in rows if r["completeness_gap"] is not None
            and r["model"] == "trained" and r["target"] == "logit"]
    out["trained_abs_completeness_gap"] = {"median": float(np.median(gaps)),
                                           "p95": float(np.quantile(gaps, 0.95)),
                                           "max": float(np.max(gaps))}
    return out


def attribution_vs_effect(att, logits):
    """Does a map's score track how much the prediction really used the substructure?"""
    from common import spearman
    z = {(r["seed"], r["group"], r["image"], r["draw"]): r for r in logits
         if r["model"] == "trained"}
    out = {}
    for c in SUBS:
        def margin(s, g, image, c=c):
            return np.mean([z[s, g, image, d][f"z_{c}"] - z[s, g, image, d]["z_no_sub"]
                            for d in DRAWS])
        for metric in ("ig_over_input_0.25", "radial_enrichment_f50", "enrichment_f50"):
            per_seed = []
            for s in SEEDS:
                r = [x for x in att if x["model"] == "trained" and x["seed"] == s
                     and x["class"] == c and x["signal"] == "nominal"
                     and x["target"] == "contrast"]
                effect = [abs(margin(s, x["group"], f"{c}_nominal")
                              - margin(s, x["group"], f"{c}_smooth_twin")) for x in r]
                per_seed.append(spearman(np.array([x[metric] for x in r]), np.array(effect)))
            out.setdefault(c, {})[metric] = {"rho_by_seed": per_seed,
                                             "mean": float(np.mean(per_seed)),
                                             "seed_ci95": [float(v) for v in seed_ci(per_seed)]}
    return out


def deletion(rows):
    index = {(r["seed"], r["group"], r["image"], r["ranking"]): r for r in rows}
    groups = sorted({r["group"] for r in rows})
    images = list(dict.fromkeys(r["image"] for r in rows))
    ranks = list(dict.fromkeys(r["ranking"] for r in rows))
    out = {}
    for image in images:
        for key in ("deletion_auc", "insertion_auc"):
            t = {k: np.array([[index[s, g, image, k][key] for g in groups] for s in SEEDS])
                 for k in ranks}
            out.setdefault(image, {})[key] = {
                k: stats(v) | {"minus_ig_abs": stats(v - t["ig_abs"])} for k, v in t.items()}
        out[image]["p_blank_by_seed"] = [index[s, groups[0], image, "ig_abs"]["p_blank"]
                                         for s in SEEDS]
    return out


def consistency(rows, keys, unit):
    cells = defaultdict(list)
    for r in rows:
        cells[r["model"], r["image"], r[unit] if unit in r else None].append(r)
    out = {}
    for model in ("trained", "random"):
        for image in dict.fromkeys(r["image"] for r in rows):
            sub = [r for r in rows if r["model"] == model and r["image"] == image]
            res = {"n": len(sub)}
            for k in keys:
                g = defaultdict(list)
                for r in sub:
                    g[r["group"]].append(r[k])
                per_group = np.array([np.nanmean(v) for v in g.values()])
                res[k] = {"mean": float(per_group.mean()), "group_ci95":
                          group_bootstrap(per_group)}
                if unit == "seed":
                    res[k]["per_seed"] = [float(np.mean([r[k] for r in sub if r["seed"] == s]))
                                          for s in SEEDS]
            out.setdefault(model, {})[image] = res
    return out


def pairing(work: Path):
    info = json.loads((work / "pairing.json").read_text())
    groups, out = info["groups"], {}
    for name in MODELS[1:]:
        r = [g[name] for g in groups]
        out[name] = {k: sum(x[k] for x in r) for k in r[0] if k.endswith("_equal")} | {
            "host_mass_factor_mean": float(np.mean([x["host_mass_factor"] for x in r])),
            "host_mass_factor_range": [min(x["host_mass_factor"] for x in r),
                                       max(x["host_mass_factor"] for x in r)],
            "n_point_masses": sorted({x["n_point_masses"] for x in r})}
        if "effective_radius" in r[0]:
            d = [x["effective_radius"] - g["target_radius"] for x, g in zip(r, groups)]
            out[name]["ring_growth_arcsec_mean_min_max"] = [float(np.mean(d)), min(d), max(d)]
    return {"n_groups": len(groups), "packages": info["packages"],
            "benchmark_manifest_sha256": info["benchmark_manifest_sha256"],
            "generator_sha256": info["generator_sha256"],
            "host": groups[0]["host_kwargs"], "shear": groups[0]["shear_kwargs"],
            "constant_host_and_shear": all(g["host_kwargs"] == groups[0]["host_kwargs"] and
                                           g["shear_kwargs"] == groups[0]["shear_kwargs"]
                                           for g in groups), "images": out}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=RESULTS)
    a = p.parse_args()
    fp = read_csv(a.out / "footprints.csv")
    included = {(r["signal"], r["class"], r["group"]): r["included"] == "True" for r in fp}
    logits = read_csv(a.out / "counterfactual_logits.csv")
    att = read_csv(a.out / "attribution_footprint.csv")
    summary = {
        "pairing": pairing(a.work),
        "footprints": {f"{s}_{c}": {
            "n": sum(1 for r in fp if (r["signal"], r["class"]) == (s, c)),
            "excluded": sum(1 for r in fp if (r["signal"], r["class"]) == (s, c)
                            and r["included"] != "True"),
            **{k: float(np.median([r[k] for r in fp if (r["signal"], r["class"]) == (s, c)]))
               for k in ("snr", "radial_power_fraction", "n_f50", "input_share_f50",
                         "f50_in_annulus_0.25", "template_auc_4_draws")}}
            for s in ("ring_matched", "nominal", "naive") for c in SUBS},
        "counterfactuals": counterfactuals(logits),
        "attribution": attribution(att, included),
        "attribution_vs_local_effect": attribution_vs_effect(att, logits),
        "deletion_insertion": deletion(read_csv(a.out / "deletion_insertion.csv")),
        "d4": consistency(read_csv(a.out / "d4_consistency.csv"),
                          ("rho", "rho_misaligned", "rho_residual", "rho_residual_misaligned",
                           "prediction_flip", "abs_dp_true"), "seed"),
        "seed_agreement": consistency(read_csv(a.out / "seed_consistency.csv"),
                                      ("rho", "rho_residual"), "pair"),
    }
    write_json(a.out / "summary.json", summary)
    print("wrote", a.out / "summary.json")


if __name__ == "__main__":
    main()
