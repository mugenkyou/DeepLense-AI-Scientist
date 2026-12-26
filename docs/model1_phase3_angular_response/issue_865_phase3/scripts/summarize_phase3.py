"""Merge the scored parts, aggregate, and apply the frozen decision rules (#865 Phase 3).

    python issue_865_phase3/scripts/summarize_phase3.py --parts <dir> --renders <dir>
        --parts-ss3 <dir> --out issue_865_phase3/results
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import angular_effect  # noqa: F401  (adds the earlier phases to the path)
import numpy as np

from common import SEEDS, group_bootstrap, read_csv, write_csv, write_json
from summarize import stats

NULL_LIMIT = 0.093
ENDPOINTS = {  # name: columns added, columns subtracted
    "angular": (("axion",), ("axion_rings",)),
    "angular_smeared": (("smeared",), ("smeared_rings",)),
    "arrangement": (("axion", "smeared_rings"), ("axion_rings", "smeared")),
    "axion_minus_smeared": (("axion",), ("smeared",)),
    "full": (("axion",), ()),
    "full_rings": (("axion_rings",), ()),
    "full_smeared": (("smeared",), ()),
    "angular_rings3": (("axion",), ("axion_rings3",)),
    "angular_uniform": (("axion",), ("axion_uniform",)),
    **{f"{n}{v}": (tuple(c + v for c in a), tuple(c + v for c in b))
       for v in ("_sim", "_clean")
       for n, a, b in (("angular", ("axion",), ("axion_rings",)),
                       ("angular_smeared", ("smeared",), ("smeared_rings",)),
                       ("arrangement", ("axion", "smeared_rings"), ("axion_rings", "smeared")))},
}


def table(rows, name):
    """``(seeds, groups)`` values of one endpoint, averaged over noise draws."""
    plus, minus = ENDPOINTS[name]
    cells = {}
    for r in rows:
        if r[plus[0]] is not None:
            cells.setdefault((r["seed"], r["group"]), []).append(
                sum(r[c] for c in plus) - sum(r[c] for c in minus))
    seeds = sorted({k[0] for k in cells}, key=str)
    groups = sorted({k[1] for k in cells})
    if len({len(v) for v in cells.values()}) != 1 or len(cells) != len(seeds) * len(groups):
        raise SystemExit("missing or duplicate rows")
    return np.array([[np.mean(cells[s, g]) for g in groups] for s in seeds])


def describe(t):
    v = np.sort(t.mean(0))
    k = len(v) // 10
    return stats(t) | {"trimmed_mean_10": float(v[k:len(v) - k].mean()),
                       "min": float(v[0]), "max": float(v[-1])}


def shared_size(t):
    """Root mean product over seed pairs: the size of a response that seeds agree on."""
    per_group = np.mean([t[i] * t[j] for i, j in combinations(range(len(t)), 2)], 0)

    def root(x):
        return float(np.sign(x) * np.sqrt(abs(x)))
    return {"value": root(per_group.mean()),
            "group_ci95": [root(x) for x in group_bootstrap(per_group)]}


def verdict(s, positive, null):
    lo, hi = zip(s["group_ci95"], s["seed_ci95"])
    return positive if min(lo) > 0 else null if max(hi) < NULL_LIMIT else "unresolved"


def load(folder):
    return [r for f in sorted(folder.glob("effects_*.csv")) for r in read_csv(f)]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--parts", type=Path, required=True)
    p.add_argument("--renders", type=Path, required=True)
    p.add_argument("--parts-ss3", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    info = []
    for f in sorted(a.renders.glob("groups_*.npz")):
        with np.load(f) as z:
            info += json.loads(str(z["info"]))
    ok = [i for i in info if not i["error"]]
    failed = [i for i in info if i["error"]]
    rows = load(a.parts)
    groups = sorted({int(r["group"]) for r in rows})
    if groups != [i["group"] for i in ok]:
        raise SystemExit("scored groups differ from rendered groups")
    by = {m: [r for r in rows if r["model"] == m] for m in ("trained", "random", "ridge")}
    trained = {k: table(by["trained"], k) for k in ENDPOINTS}
    if trained["angular"].shape[0] != len(SEEDS):
        raise SystemExit("expected five seeds")
    out = {"n_groups": len(ok), "failed_groups": failed,
           "trained": {k: describe(t) for k, t in trained.items()},
           "ridge": {k: describe(table(by["ridge"], k)) for k in ENDPOINTS},
           "ridge_max_abs_angular": max(float(np.abs(table(by["ridge"], k)).max())
                                        for k in ("angular", "angular_smeared"))}
    if by["random"]:
        out["random"] = {k: describe(table(by["random"], k)) for k in ("angular", "full")}
    out["shared_size"] = {k: shared_size(trained[k]) for k in
                          ("angular", "angular_smeared", "arrangement", "axion_minus_smeared")}
    length = np.array([i["half_length"] for i in ok])
    inside = length < np.array([i["target_radius"] for i in ok])
    out["by_length"] = {
        name: {"n": int(m.sum()), **{k: describe(trained[k][:, m]) for k in
                                     ("angular", "angular_smeared", "arrangement")},
               "shared_size_arrangement": shared_size(trained["arrangement"][:, m])}
        for name, m in (("inside_ring", inside), ("beyond_ring", ~inside))}
    if a.parts_ss3:
        ss = [r for r in load(a.parts_ss3) if r["model"] == "trained"]
        first = len({r["group"] for r in ss})
        out["supersampled"] = {k: {"ss3": describe(table(ss, k)),
                                   "ss1_same_groups": describe(trained[k][:, :first])}
                               for k in ("angular", "angular_smeared", "arrangement")}
    main_, arr = out["trained"]["angular"], out["trained"]["arrangement"]
    first = verdict(main_, "A reproducible", "B not reproduced")
    if out["ridge_max_abs_angular"] >= 1e-6 and first.startswith("A"):
        first = "unresolved"
    second = verdict(arr, "attributed", "not attributed")
    out["decisions"] = {
        "primary": first if first != "unresolved" else "C inconclusive",
        "smaller_than_phase2": main_["group_ci95"][1] < 0.185, "arrangement": second,
        "question_answered_yes": first.startswith("A") and second == "attributed",
        "robust": all(verdict(out["trained"][f"angular{v}"], "yes", "") == "yes"
                      for v in ("_sim", "_clean")) and first.startswith("A")}
    if len(failed) > 0.05 * len(info):
        raise SystemExit("more than 5% of the renders failed: the protocol stops here")
    write_json(a.out / "summary.json", out)
    write_csv(a.out / "effects.csv", rows)
    write_csv(a.out / "groups.csv", ok)
    write_csv(a.out / "per_group.csv", [
        {"group": g, **{k: trained[k][:, n].mean() for k in ("angular", "angular_smeared",
                                                             "arrangement", "full")},
         **{f"angular_seed{s}": trained["angular"][s][n] for s in SEEDS},
         **{f"arrangement_seed{s}": trained["arrangement"][s][n] for s in SEEDS}}
        for n, g in enumerate(groups)])
    write_csv(a.out / "per_seed.csv", [
        {"seed": s, **{k: trained[k][s].mean() for k in ENDPOINTS}} for s in SEEDS])
    print(json.dumps(out["decisions"], indent=1))
    for k in ENDPOINTS:
        s = out["trained"][k]
        print(f"{k:24}{s['mean']:8.3f}", np.round(s["group_ci95"], 3), np.round(s["seed_ci95"], 3),
              np.round(s["per_seed"], 3))


if __name__ == "__main__":
    main()
