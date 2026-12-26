"""Recompute the README's tables from the raw scores, without the Phase 3 code (NumPy only).

Written for this folder after the experiment; it is not one of the frozen scripts. It checks
``effects.csv`` against its recorded SHA-256, compares means and seed intervals with
``results/summary.json``, and prints the exploratory subset of long vortices.

    python docs/model1_phase3_angular_response/check_results.py <effects.csv>
"""

import csv
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
EFFECTS_SHA256 = "5c1590f1888655935a474b56889c1e1849474e622dedbdf76deda49ce406e0a8"
T4 = 2.776445  # Student-t, 95%, 4 degrees of freedom
CONTRASTS = {
    "angular": ("axion", "-axion_rings"),
    "angular_smeared": ("smeared", "-smeared_rings"),
    "arrangement": ("axion", "-axion_rings", "-smeared", "smeared_rings"),
    "axion_minus_smeared": ("axion", "-smeared"),
    "full": ("axion",),
    "angular_uniform": ("axion", "-axion_uniform"),
}


def table(rows, model, terms):
    """``(seeds, groups)`` means over the four noise draws."""
    seeds = sorted({r["seed"] for r in rows if r["model"] == model})
    out, n = np.zeros((2, len(seeds), 1000))
    for r in rows:
        if r["model"] == model:
            at = seeds.index(r["seed"]), int(r["group"])
            out[at] += sum(-float(r[t[1:]]) if t[0] == "-" else float(r[t]) for t in terms)
            n[at] += 1
    if not (n == 4).all():
        raise SystemExit("missing or duplicate rows")
    return out / n


def t975(df, z=1.959964):
    """97.5% point of Student's t (series in 1/df; good to 0.001 for df above 8)."""
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def joint_interval(t):
    """95% interval over lenses and seeds together: crossed random effects, Satterthwaite df."""
    a, b = t.shape
    seed, lens, mean = t.mean(1), t.mean(0), t.mean()
    rest = ((t - seed[:, None] - lens + mean) ** 2).sum() / ((a - 1) * (b - 1))
    parts = seed.var(ddof=1) / a, lens.var(ddof=1) / b, rest / (a * b)
    var = parts[0] + parts[1] - parts[2]
    df = var**2 / (parts[0] ** 2 / (a - 1) + parts[1] ** 2 / (b - 1)
                   + parts[2] ** 2 / ((a - 1) * (b - 1)))
    half = t975(df) * var**0.5
    return mean - half, mean + half


def main():
    raw = Path(sys.argv[1]).read_bytes()
    if sha256(raw).hexdigest() != EFFECTS_SHA256:
        raise SystemExit("effects.csv: unexpected SHA-256")
    rows = list(csv.DictReader(raw.decode().splitlines()))
    summary = json.loads((RESULTS / "summary.json").read_text())["trained"]
    with open(RESULTS / "groups.csv", newline="") as fh:
        length = np.array([float(r["half_length"]) for r in csv.DictReader(fh)])

    print("All 1,000 lenses, five CNNs: mean, seed interval, joint interval")
    for name, terms in CONTRASTS.items():
        t = table(rows, "trained", terms)
        half = T4 * t.mean(1).std(ddof=1) / 5**0.5
        seed = t.mean() - half, t.mean() + half
        want = summary[name]
        if not np.allclose([t.mean(), *seed], [want["mean"], *want["seed_ci95"]], atol=1e-6):
            raise SystemExit(f"{name}: differs from summary.json")
        print(f"  {name:20}{t.mean():+8.4f}", *(np.round(v, 3) for v in (seed, joint_interval(t))))

    long = length >= 0.5
    print(f"Exploratory: {long.sum()} lenses with half-length of at least 0.5 arcsec")
    for name in ("arrangement", "axion_minus_smeared"):
        t = table(rows, "trained", CONTRASTS[name])[:, long]
        print(f"  {name:20}{t.mean():+8.4f}", np.round(joint_interval(t), 3))

    print("Ridge baseline: mean, rms per lens (all lenses; long vortices)")
    for name, terms in CONTRASTS.items():
        t = table(rows, "ridge", terms)[0]
        print(f"  {name:20}", *(f"{v.mean():+8.4f}{(v**2).mean() ** 0.5:8.4f}"
                                for v in (t, t[long])))
    print("OK: means and seed intervals match results/summary.json")


if __name__ == "__main__":
    main()
