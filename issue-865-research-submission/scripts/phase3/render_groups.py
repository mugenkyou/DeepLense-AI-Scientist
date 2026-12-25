"""Render ring-matched axion pairs for new groups (#865 Phase 3).

Runs in the pinned simulator environment, like ``gen_model1_distribution_shift.py``, whose
seeding, ring matching, rendering and noise code it calls. Per group, three noiseless models:

* ``no_sub``   the smooth lens, which is the exact smooth twin of a ring-matched image;
* ``axion``    the 100-point vortex, host mass lowered so the Einstein radius is unchanged;
* ``smeared``  the same host, with every vortex point spread evenly around its own circle
  about the lens centre. The substructure's mass profile is the same at every radius; only
  its angular arrangement is gone.

``*_rings`` is no_sub plus that lens's light difference with its angular structure removed
(Phase 2's ``ring_spread``). Counts are drawn for all five with the same noise streams.

    python issue_865_phase3/scripts/render_groups.py <out> --namespace 865 --groups 1000
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "issue_865_phase2" / "scripts")]

import gen_model1_distribution_shift as gen  # noqa: E402
from phase2 import ring_spread  # noqa: E402

MODELS = ("no_sub", "axion", "smeared")
COUNTS = (*MODELS, "axion_rings", "smeared_rings")
DRAWS, SHARD = 4, 10


def smear(lens):
    """Replace ``lens``'s point masses by circles of the same mass, by Newton's theorem."""
    from lenstronomy.LensModel.lens_model import LensModel

    points = lens.kwargs_lens_list[2:]
    radius = np.hypot([p["center_x"] for p in points], [p["center_y"] for p in points])
    order = np.argsort(radius)
    radius = radius[order]
    mass = np.append(0, np.cumsum(np.array([p["theta_E"] for p in points])[order] ** 2))

    class Smeared(LensModel):
        def ray_shooting(self, x, y, kwargs, k=None):
            bx, by = super().ray_shooting(x, y, kwargs, k=k)
            r2 = x**2 + y**2
            a = mass[np.searchsorted(radius, np.sqrt(r2))] / np.maximum(r2, 1e-30)
            return bx - a * x, by - a * y

    lens.lens_model_class = Smeared(["SIE", "SHEAR"])
    lens.kwargs_lens_list = lens.kwargs_lens_list[:2]
    return lens


def noise(model, streams, namespace, group, draw):
    """Phase 1's streams: draw 0 is the benchmark's own, the rest are fresh."""
    if draw == 0:
        return gen.simulate_observation(model, streams)
    np.random.seed(np.random.SeedSequence([865, namespace, group, draw]).generate_state(4))
    return gen.noisy_counts(model, streams["exposure"])


def render_group(group, namespace):
    make, setup, _ = gen.backend()
    streams = gen.seeds(group, namespace)
    streams["exposure"] = 10 ** np.random.RandomState(streams["observation"]).uniform(3, 3.5)

    def build(label, factor=1.0):
        np.random.seed(streams["lens"])
        lens = make(label)
        lens.make_single_halo(gen.HOST * factor)
        setup[label](lens)
        np.random.seed(streams["source"])
        lens.make_source_light()
        return lens

    base = build("no_sub")
    target = gen.host_radius(base)
    points = build("axion").kwargs_lens_list[2:]
    factor = gen.match_factor(target, points)
    axion = build("axion", factor)
    if axion.kwargs_lens_list[2:] != points or axion.kwargs_source != base.kwargs_source:
        raise ValueError("unpaired realisation")
    inside, h = gen.enclosed(target, points), gen.host_radius(axion)
    residual = (h + np.sqrt(h * h + 4 * inside)) / 2 - target
    if abs(residual) > 1e-6:
        raise ValueError("ring match failed")

    models = np.stack([gen.render_image_model(x)
                       for x in (base, axion, smear(copy(axion)))])
    rings = [models[0] + ring_spread(m - models[0], models[0]) for m in models[1:]]
    counts = np.stack([[noise(m, streams, namespace, group, k) for k in range(DRAWS)]
                       for m in (*models, *rings)])
    if not np.isfinite(models).all() or counts.max() > 65535:
        raise ValueError("non-finite model or count overflow")
    xy = np.array([[p["center_x"], p["center_y"]] for p in points])
    source = base.kwargs_source[0]
    info = {"group": group, "error": "", **streams, "axion_mass": float(axion.axion_mass),
            "half_length": float(np.hypot(*xy.T).max()),
            "angle": float(np.arctan2(*xy[-1][::-1]) % np.pi),
            "source_x": float(source["center_x"]), "source_y": float(source["center_y"]),
            "target_radius": target, "ring_residual": float(residual),
            "host_mass_factor": float(factor),
            "mass_inside_ring": float(inside / sum(p["theta_E"] ** 2 for p in points))}
    return models, counts.astype(np.uint16), info


def render_shard(job):
    out, namespace, groups = job
    path = out / f"groups_{groups[0]:04}.npz"
    if path.exists():
        return
    done, info = [], []
    for g in groups:
        try:
            m, c, i = render_group(g, namespace)
            done.append((g, m, c, i["exposure"]))
        except Exception as e:  # recorded and reported, never replaced by another group
            i = {"group": g, "error": f"{type(e).__name__}: {e}"}
        info.append(i)
    part = path.with_suffix(".part")
    with open(part, "wb") as fh:
        np.savez_compressed(fh, groups=np.array([d[0] for d in done]),
                            models=np.array([d[1] for d in done]),
                            counts=np.array([d[2] for d in done]),
                            exposure=np.array([d[3] for d in done]), info=json.dumps(info))
    part.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--namespace", type=int, required=True)
    p.add_argument("--groups", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--supersampling", type=int, default=1)
    a = p.parse_args()
    if a.supersampling != 1:  # the generator fixes this at 1; a rendering check changes it
        from lenstronomy.ImSim import image_model
        stock = image_model.ImageModel
        image_model.ImageModel = lambda *x, **k: stock(*x, **{**k, "kwargs_numerics": {
            "supersampling_factor": a.supersampling, "supersampling_convolution": False}})
    a.out.mkdir(parents=True, exist_ok=True)
    packages = gen.backend()[2]
    gen.backend()[0]("no_sub")  # creates colossus's cache folder before workers race for it
    (a.out / "render.json").write_text(json.dumps(
        {"namespace": [360, a.namespace], "groups": a.groups, "packages": packages,
         "supersampling": a.supersampling}, indent=1) + "\n")
    ids = list(range(a.groups))
    jobs = [(a.out, a.namespace, ids[i:i + SHARD]) for i in range(0, a.groups, SHARD)]
    with ProcessPoolExecutor(a.workers) as pool:  # fork: the patch above reaches workers
        list(pool.map(render_shard, jobs))
    print("rendered", a.groups, "groups in", len(jobs), "files")


if __name__ == "__main__":
    main()
