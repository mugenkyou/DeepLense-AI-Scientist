"""Render the study's images: matched control, smooth twin, real and smeared vortex.

Same file layout and noise rule as ``render.py``. Only vortices with L >= ``--min-length`` get
the fitted control; the others are listed as skipped.

    python render_matched.py <out> --namespace 868 --groups 1200     (pinned simulator environment)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from controls2 import fit_positive
from render import DRAWS, build, build_group, gen, noise_fields, observe

IMAGES = ("matched", "twin", "real", "smear")
SHARD = 8


def shard(job):
    out, namespace, groups, least = job
    path = out / f"groups_{groups[0]:04}.npz"
    if path.exists():
        return
    done, info = [], []
    for g in groups:
        try:
            streams, lenses, i = build_group(g, namespace)
            t = streams["exposure"]
            if i["half_length"] < least:
                info.append(i | {"error": "skipped: short vortex"})
                continue
            fit = i | {"axion": build(streams, "axion")}
            _, _, lenses["matched"], notes = fit_positive(lenses, fit, t)
            if notes["lowest_density"] <= 0 or notes["radius_error"] > 1e-3:
                raise ValueError("control violates its physical limits")
            m = np.stack([gen.render_image_model(lenses[k]) for k in IMAGES])
            fields = [noise_fields(namespace, g, d) for d in range(DRAWS)]
            c = np.stack([[observe(x, t, f) for f in fields] for x in m])
            if not np.isfinite(c).all() or c.max() > 65535:
                raise ValueError("non-finite image or count overflow")
            done.append((g, m.astype(np.float32), c.astype(np.uint16), t))
            info.append(i | notes)
        except Exception as e:  # recorded and reported, never replaced
            info.append({"group": g, "error": f"{type(e).__name__}: {e}"})
    part = path.with_suffix(".part")
    with open(part, "wb") as fh:
        np.savez_compressed(fh, groups=np.array([d[0] for d in done], int),
                            models=np.array([d[1] for d in done]),
                            counts=np.array([d[2] for d in done]),
                            exposure=np.array([d[3] for d in done]), info=json.dumps(info))
    part.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--namespace", type=int, required=True)
    p.add_argument("--groups", type=int, required=True)
    p.add_argument("--min-length", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    make, _, packages = gen.backend()
    make("no_sub")
    (a.out / "render.json").write_text(json.dumps(
        {"namespace": [360, a.namespace], "groups": a.groups, "images": IMAGES, "draws": DRAWS,
         "min_length": a.min_length, "packages": packages}, indent=1) + "\n")
    ids = list(range(a.groups))
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(shard, [(a.out, a.namespace, ids[i:i + SHARD], a.min_length)
                              for i in range(0, a.groups, SHARD)]))
    print("done")


if __name__ == "__main__":
    main()
