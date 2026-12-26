"""Is the leftover ring mismatch a property of smooth circular mass, or of a weak fit?

Added AFTER the pilot failed its criteria. Refits the long pilot lenses with 9 and with 18 annuli,
without the pull towards the vortex's own mass and with more iterations. Images only.

    python fit_limit.py <out.json> --groups 48     (pinned simulator environment)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import controls
import numpy as np
from render import build_group, gen

COARSE = controls.EDGES.copy()
FINE = np.sort(np.append(COARSE, (COARSE[1:] + COARSE[:-1]) / 2))


def refit(group):
    from render import build
    streams, lenses, info = build_group(group, 8680)
    if info["half_length"] < 0.5:
        return None
    info["axion"], t = build(streams, "axion"), streams["exposure"]
    row = {"group": group, "half_length": info["half_length"]}
    original = controls.least_squares
    controls.PULL = 1e-4  # only keeps the normal equations solvable
    controls.least_squares = lambda f, x: original(f, x, steps=20)
    try:
        for name, edges in (("annuli9", COARSE), ("annuli18", FINE)):
            controls.EDGES = edges
            real, noise, out = controls.fit_controls(lenses, info, t)
            lens, notes = out["annuli"]
            d = controls.rings(gen.render_image_model(lens)) - controls.rings(real)
            row[name] = {"ring_snr": float(np.sqrt(((d / noise) ** 2).sum())),
                         "lowest_density": notes["lowest_density"]}
    finally:
        controls.least_squares = original
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--groups", type=int, default=48)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    gen.backend()[0]("no_sub")
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for r in pool.map(refit, range(a.groups)) if r]
    s = {k: {"median": float(np.median([r[k]["ring_snr"] for r in rows])),
             "p90": float(np.quantile([r[k]["ring_snr"] for r in rows], 0.9)),
             "lowest_density": min(r[k]["lowest_density"] for r in rows)} for k in ("annuli9", "annuli18")}
    a.out.write_text(json.dumps({"n": len(rows), "summary": s, "lenses": rows}, indent=1) + "\n")
    print(len(rows), s)
