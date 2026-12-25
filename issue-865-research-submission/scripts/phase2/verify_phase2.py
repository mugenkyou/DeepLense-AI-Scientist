"""Independent checks of the Phase 2 numbers. Stops at the first failure.

1. Phase 1 files are unchanged; its checkpoints and renders have the recorded hashes.
2. Twin construction: effective radii match, recomputed from the lens parameters' record.
3. End-point margins of every map equal Phase 1's separately computed logits.
4. IG of two maps against a float64 CPU loop written here, and 256 against 1,024 steps.
5. The headline metric recomputed from the saved maps with separate code.

    python issue_865_phase2/scripts/verify_phase2.py --work <phase 1 work> --maps <dir>
        --checkpoints <dir> --out issue_865_phase2/results --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compute_twin_ig import contrast_ig
from phase2 import BASELINES, PAIRS, ROOT, Data, contrast_target

from common import RESULTS, SEEDS, file_sha256, read_csv, write_json
from models import CHECKPOINT_SHA256, RIDGE_SHA256, Net


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("work", "maps", "checkpoints", "out"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    report = {}

    def check(name, value, limit):
        report[name] = {"value": float(value), "limit": limit, "ok": bool(value <= limit)}
        print(f"{'ok  ' if value <= limit else 'FAIL'} {name}: {value:.3g} (limit {limit})")

    lines = (ROOT / "issue_865_phase2" / "phase1_files.sha256").read_text().splitlines()
    check("phase 1 files changed", sum(file_sha256(ROOT / f) != h for h, f in
                                       (x.split("  ") for x in lines)), 0)
    recorded = dict(reversed(x.split("  ")) for x in
                    (RESULTS / "SHA256SUMS").read_text().splitlines())
    check("phase 1 work files changed", sum(
        file_sha256(a.work / f[5:]) != h for f, h in recorded.items() if f[:5] == "work/"), 0)
    check("checkpoint hashes wrong", sum(
        file_sha256(a.checkpoints / f"cnn_medium_s4_seed{s}.pt") != CHECKPOINT_SHA256[s]
        for s in SEEDS) + (file_sha256(a.checkpoints / "radial_baseline.npz") != RIDGE_SHA256), 0)

    audit = json.loads((a.work / "pairing.json").read_text())["groups"]
    host = audit[0]["target_radius"]
    check("twin radius, max error in arcsec", max(
        abs(host * g[f"{c}_smooth_twin"]["host_mass_factor"] ** 0.5
            - g[f"{c}_nominal"]["effective_radius"]) for g in audit for c in ("cdm", "axion")),
        1e-9)
    check("twin with substructure, other source, shear or host shape", sum(
        g[f"{c}_smooth_twin"]["n_point_masses"] != 0
        or not all(g[f"{c}_{k}"][f"{q}_equal"] for k in ("smooth_twin", "nominal", "ring_matched")
                   for q in ("source", "shear", "host_shape", "background_noise"))
        for g in audit for c in ("cdm", "axion")), 0)

    logits = {(r["model"], r["seed"], r["group"], r["image"]): r for r in
              read_csv(RESULTS / "counterfactual_logits.csv") if r["draw"] == 0}
    rows = {(r["model"], r["seed"], r["group"], r["class"], r["signal"], r["baseline"]): r
            for r in read_csv(a.out / "map_scores.csv")}
    ring = np.hypot(*(np.indices((150, 150)) - 74.5)).astype(int)
    with np.load(a.work / "footprints.npz") as z:
        masks = {q: z[f"{q[1]}_{q[0]}_masks"][:, 0] for q in PAIRS}
    ends = metric = 0.0
    data = worst = None
    for path in sorted(a.maps.glob("twin_ig_*_seed*.npz")):
        kind, seed = path.stem.split("_")[2], int(path.stem[-1])
        with np.load(path) as z:
            maps, info, groups = z["maps"], z["info"], z["groups"]
        data = data or Data(a.work, groups)
        if kind == "trained" and seed == 0:
            k = np.unravel_index(np.abs(info[..., 2]).argmax(), info.shape[:3])
            worst = [(int(k[0]), int(k[1]), int(k[2]), maps[k]), (14, 0, 0, maps[14, 0, 0])]
        for n, g in enumerate(groups):
            for i, q in enumerate(PAIRS):
                if kind == "trained":
                    for end, image in ((0, q[2]), (1, q[3])):
                        r = logits[kind, seed, g, image]
                        ends = max(ends, abs(info[n, i, 0, end] - r[f"z_{q[0]}"] + r["z_no_sub"]))
                x, base = data.ends(n, q, "twin")
                ig, delta, m = np.abs(maps[n, i, 0].astype(float)), np.abs(x - base), masks[q][g]
                expected = 0.0
                for b in np.unique(ring[m]):
                    r = ring == b
                    if delta[r].sum() > 0:
                        expected += ig[r].sum() / delta[r].sum() * delta[r & m].sum()
                got = rows[kind, seed, g, q[0], q[1], "twin"]["radial_enrichment_f50"]
                metric = max(metric, abs(ig[m].sum() / expected - got))
    # float32 GPU margins move by about 2e-3 with the batch size alone.
    check("end-point margins against Phase 1 logits", ends, 5e-3)
    check("headline metric, separate code", metric, 1e-5)

    net, cpu = Net(a.checkpoints, 0, a.device), Net(a.checkpoints, 0, "cpu")
    slow = cpu.model.double()
    for n, i, j, saved in worst:
        q = PAIRS[i]
        x, base = data.ends(n, q, BASELINES[j])
        tag = f"group {data.groups[n]} {q[2]} {BASELINES[j]}"
        x1, b1 = (torch.as_tensor(cpu.normalise(v).astype(np.float64)) for v in (x, base))
        grad = torch.zeros_like(x1)
        for s in range(256):
            u = (b1 + (s + 0.5) / 256 * (x1 - b1)).requires_grad_(True)
            z = slow(u[None, None])[0]
            grad += torch.autograd.grad(z[contrast_target(q)] - z[0], u)[0]
        exact = ((x1 - b1) * grad / 256).numpy()
        check(f"float64 CPU loop, {tag}", np.abs(exact - saved).max() / np.abs(exact).max(), 0.02)
        fine, r = contrast_ig(net, x, base, contrast_target(q), steps=1024)
        check(f"1,024 steps, {tag}, relative L1", np.abs(fine - saved).sum()
              / np.abs(fine).sum(), 0.05)
        check(f"1,024 steps, {tag}, gap in logits", abs(r["completeness_gap"]), 0.05)
    write_json(a.out / "verification.json", report)
    if not all(r["ok"] for r in report.values()):
        raise SystemExit("verification failed")


if __name__ == "__main__":
    main()
