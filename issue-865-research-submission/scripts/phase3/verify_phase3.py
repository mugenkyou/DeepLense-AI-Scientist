"""Independent checks of Phase 3; stops with an error if any check fails.

    python issue_865_phase3/scripts/verify_phase3.py --work <dir with phase3, phase3_old,
        phase3_regress, bench> --checkpoints <dir> --out issue_865_phase3/results
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from hashlib import sha256
from pathlib import Path

import angular_effect as ae
import numpy as np
import torch
from phase2 import BINS, ROOT

from models import CHECKPOINT_SHA256, Net

PHASE3 = ROOT / "issue_865_phase3"
CPU_LIMIT = 1e-4  # float32 on the CPU against float64, per value
MEAN_LIMIT = 0.002  # GPU against CPU, on the averages that are reported
CHECK_GROUPS = (0, 333, 666, 999)


def manifest_ok(path):
    lines = [x.split(maxsplit=1) for x in path.read_text().splitlines()]
    return all(sha256((ROOT / n.lstrip("*")).read_bytes()).hexdigest() == h for h, n in lines)


def shards(folder):
    for f in sorted(folder.glob("groups_*.npz")):
        with np.load(f) as z:
            yield {k: z[k] for k in ("groups", "models", "counts", "exposure")} | {
                "info": json.loads(str(z["info"]))}


def slow_rings(d, light):
    """Angular structure removed, written without bincount."""
    out = np.zeros_like(light)
    for b in range(int(BINS.max()) + 1):
        ring = BINS == b
        out[ring] = light[ring] * (math.fsum(d[ring]) / math.fsum(light[ring]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    ok, num = {}, {}
    ok["protocol_and_scripts_frozen"] = manifest_ok(PHASE3 / "protocol.sha256")
    ok["phase1_and_phase2_files_unchanged"] = manifest_ok(PHASE3 / "earlier_files.sha256")

    # The renderer reproduces the benchmark renders of Phase 1 bit for bit.
    with np.load(a.work / "bench" / "renders.npz") as z:
        names = list(z["names"])
        pick = [names.index("no_sub"), names.index("axion_ring_matched")]
        old_models, old_counts = z["models"], z["counts"]
    same = [np.array_equal(s["models"][i, :2], old_models[g, pick])
            and np.array_equal(s["counts"][i, :2], old_counts[g, pick])
            for folder in ("phase3_regress", "phase3_old") for s in shards(a.work / folder)
            for i, g in enumerate(s["groups"])]
    num["regression_groups"] = len(same)
    ok["old_renders_reproduced_exactly"] = len(same) == 110 and all(same)

    # New groups: complete, finite, ring totals kept, no image or lens seen before.
    seen = {sha256(c.tobytes()).hexdigest() for c in old_counts.reshape(-1, 150, 150)}
    info, owner, checked = [], {}, {}
    repeated = 0
    ring_error = residual = 0.0
    finite, negative = True, []
    for s in shards(a.work / "phase3"):
        info += s["info"]
        for i, g in enumerate(s["groups"]):
            m, c, t = s["models"][i], s["counts"][i], s["exposure"][i]
            finite &= bool(np.isfinite(m).all())
            for x in c.reshape(-1, 150, 150):
                h = sha256(x.tobytes()).hexdigest()
                repeated += h in owner
                if owner.setdefault(h, g) != g:
                    raise SystemExit(f"groups {owner[h]} and {g} share an image")
            im = ae.images(m, c, t, 0)
            for x, y in (("axion", "axion_rings"), ("smeared", "smeared_rings")):
                gap = np.bincount(BINS.ravel(), (im[x] - im[y]).ravel())
                ring_error = max(ring_error, float(np.abs(gap).max()))
            negative.append([float((im[k] < -0.5).mean()) for k in ("axion", "axion_rings")])
            if g in CHECK_GROUPS:
                checked[int(g)] = (m, c[0, 0].astype(float), t)
    fails = [i for i in info if i["error"]]
    good = [i for i in info if not i["error"]]
    residual = max(abs(i["ring_residual"]) for i in good)
    ok["all_groups_present"] = sorted(i["group"] for i in info) == list(range(1000))
    ok["renders_finite"] = finite
    ok["ring_matched_to_1e-6_arcsec"] = residual < 1e-6
    ok["ring_totals_kept"] = ring_error < 1e-6
    # A very short vortex and its smeared version can give the same counts within a group.
    ok["no_image_seen_before"] = not seen & set(owner)

    def lens(i):
        return (i["source_x"], i["source_y"], math.log10(i["half_length"]), i["angle"])
    before = np.array([lens(i) for s in shards(a.work / "phase3_old") for i in s["info"]])
    now = np.array([lens(i) for i in good])
    gap = np.abs(now[:, None] - before[None]) / before.std(0)
    num |= {"repeated_images_within_a_group": repeated, "failed_renders": len(fails), "max_ring_total_error_counts": ring_error,
            "max_ring_residual_arcsec": residual,
            "nearest_old_lens_in_sd": float(gap.max(-1).min()),
            "mean_share_of_pixels_below_-0.5_counts_axion": float(np.mean(negative, 0)[0]),
            "mean_share_of_pixels_below_-0.5_counts_rings": float(np.mean(negative, 0)[1])}
    ok["no_lens_seen_before"] = num["nearest_old_lens_in_sd"] > 0

    # Margins again: float64 on the CPU, own spreading, own normalisation.
    with open(a.out / "effects.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    index = {(r["seed"], int(float(r["group"])), int(float(r["draw"]))): r
             for r in rows if r["model"] == "trained"}
    cpu = {}
    for f in sorted((a.work / "phase3_cpu").glob("cpu_seed*.csv")):
        with open(f, newline="") as fh:
            cpu |= {(int(r["seed"]), int(r["group"])): r for r in csv.DictReader(fh)}
    keys = ("axion", "axion_rings", "smeared", "smeared_rings")
    gpu = {(int(float(s)), g): r for (s, g, d), r in index.items() if d == 0}
    ok["cpu_run_complete"] = set(cpu) == set(gpu) and len(cpu) == 5 * len(good)
    worst, ok["class_order"] = 0.0, True
    for seed in CHECKPOINT_SHA256:
        path = a.checkpoints / f"cnn_medium_s4_seed{seed}.pt"
        raw = torch.load(path, map_location="cpu", weights_only=True)
        ok["class_order"] &= list(raw["class_names"]) == ["no_sub", "cdm", "axion"]
        net = Net(a.checkpoints, seed, "cpu").model.double()  # also checks the SHA-256
        for g, (m, twin, t) in checked.items():
            d, s = (t * (x - m[0]) for x in m[1:])
            batch = np.stack([twin, twin + d, twin + slow_rings(d, m[0]), twin + s,
                              twin + slow_rings(s, m[0])])
            x = torch.from_numpy((batch - float(raw["mean"])) / float(raw["std"]))
            with torch.no_grad():
                z = net(x[:, None]).numpy()
            margin = z[:, 2] - z[:, 0]
            for v, k in zip(margin[1:] - margin[0], keys):
                worst = max(worst, abs(v - float(cpu[seed, g][k])))
    num["max_difference_cpu_float32_float64"] = worst
    ok["checkpoints_and_margins_float64"] = worst < CPU_LIMIT and len(checked) == 4
    order = sorted(cpu)
    c, u = (np.array([[float(q[k][n]) for n in keys] for k in order]) for q in (cpu, gpu))
    num["max_difference_gpu_cpu_per_value"] = float(np.abs(c - u).max())
    for name, w in (("angular", (1, -1, 0, 0)), ("arrangement", (1, -1, -1, 1))):
        by_seed = [((x @ w).reshape(5, -1)).mean(1) for x in (c, u)]
        num[f"{name}_draw0_cpu"], num[f"{name}_draw0_gpu"] = (float(v.mean()) for v in by_seed)
        ok[f"{name}_same_on_cpu"] = float(np.abs(by_seed[0] - by_seed[1]).max()) < MEAN_LIMIT
        num[f"{name}_max_seed_shift_gpu_cpu"] = float(np.abs(by_seed[0] - by_seed[1]).max())

    # Headline numbers again from the CSV, without the summary code.
    summary = json.loads((a.out / "summary.json").read_text())
    cells = {}
    for (seed, g, _), r in index.items():
        x = {k: float(r[k]) for k in ("axion", "axion_rings", "smeared", "smeared_rings")}
        ang = x["axion"] - x["axion_rings"]
        cells.setdefault((seed, g), []).append((ang, ang - x["smeared"] + x["smeared_rings"]))
    for j, name in enumerate(("angular", "arrangement")):
        want = summary["trained"][name]
        per = {s: [] for s, _ in cells}
        for (s, _), v in cells.items():
            per[s].append(statistics.fmean(x[j] for x in v))
        means = [statistics.fmean(v) for v in per.values()]
        half = 2.776445 * statistics.stdev(means) / math.sqrt(5)
        by_group = np.mean(list(per.values()), 0)
        se = by_group.std(ddof=1) / math.sqrt(len(by_group))
        centre = statistics.fmean(means)
        ok[f"{name}_recomputed"] = (
            len(per) == 5 and abs(centre - want["mean"]) < 1e-6
            and np.allclose([centre - half, centre + half], want["seed_ci95"], atol=1e-5)
            and np.allclose([centre - 1.96 * se, centre + 1.96 * se], want["group_ci95"],
                            atol=0.25 * se))
    ridge = [abs(float(r["axion"]) - float(r["axion_rings"])) for r in rows
             if r["model"] == "ridge"]
    num["ridge_max_abs_angular"] = max(ridge)
    ok["ridge_zero"] = max(ridge) < 1e-6 and len(ridge) == 4 * len(good)
    ok["no_missing_values"] = all(math.isfinite(float(r[k])) for r in rows for k in (
        "axion", "axion_rings", "smeared", "smeared_rings", "axion_sim"))
    circles = json.loads((a.out / "check_renders.json").read_text())
    ok["no_shared_seeds"] = circles["shared_seeds"] == 0 and circles["new_seeds"] == 4000

    result = {"checks": {k: bool(v) for k, v in ok.items()}, "numbers": num}
    (a.out / "verification.json").write_text(json.dumps(result, indent=1) + "\n",
                                             encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
    if not all(ok.values()):
        raise SystemExit("FAILED: " + ", ".join(k for k, v in ok.items() if not v))


if __name__ == "__main__":
    main()
