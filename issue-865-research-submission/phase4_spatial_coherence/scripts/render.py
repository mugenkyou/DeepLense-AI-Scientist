"""Render the Phase 4 arms (runs in the pinned simulator environment).

Seeding, source, host, ring matching, PSF and pixel grid come from
``gen_model1_distribution_shift.py``. Within a group every image shares the source, shear,
host shape, exposure and noise random numbers. Images:

* ``no_sub``, ``cdm_orig`` and ``orig``: the benchmark's nominal classes;
* ``twin``: no substructure, host heavier so the Einstein radius equals that of ``orig``;
* the vortex, CDM and field arms of ``arms.py``, all in the nominal 1e12 host;
* ``rm_*``: the same arms in Phase 3's ring-matched host.

Noise has exactly the simulator's distribution (two Gaussians, then Poisson), but the Poisson
step inverts shared uniforms, so two arms differ only where their noiseless images do.

    python render.py <out> --namespace 866 --groups 2000
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.stats import poisson  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(PACKAGE.parent / "scripts"),
                str(PACKAGE / "scripts" / "phase1")]

import arms  # noqa: E402
import gen_model1_distribution_shift as gen  # noqa: E402
from common import signal_map  # noqa: E402
from render_counterfactuals import effective_radius  # noqa: E402

DRAWS, SHARD = 2, 10


def noise_fields(namespace, group, draw):
    rng = np.random.default_rng([865, 4, namespace, group, draw])
    return rng.standard_normal((150, 150)), rng.standard_normal((150, 150)), rng.random((150, 150))


def observe(model, exposure, fields):
    """``gen.noisy_counts`` with given random numbers."""
    a, b, u = fields
    rate = exposure * (model + np.sqrt(np.abs(model) / exposure) * a
                       + gen.NOMINAL_BACKGROUND_RMS * b)
    return poisson.ppf(u, rate.clip(min=0))


def population(lens):
    p = lens.kwargs_lens_list[2:]
    return (np.array([q["theta_E"] for q in p]) ** 2,
            np.array([complex(q["center_x"], q["center_y"]) for q in p]))


def with_field(lens, field):
    """``lens`` with its point masses replaced by a deflection field, computed once per grid."""
    from lenstronomy.LensModel.lens_model import LensModel

    class Field(LensModel):
        def ray_shooting(self, x, y, kwargs, k=None):
            bx, by = super().ray_shooting(x, y, kwargs, k=k)
            a = field(x + 1j * y)
            return bx - a.real, by - a.imag

    lens = copy(lens)
    lens.lens_model_class = Field(["SIE", "SHEAR"])
    lens.kwargs_lens_list = lens.kwargs_lens_list[:2]
    return lens


def cached(f):
    memo = {}

    def g(at):
        if at.size not in memo:  # one grid per render setting
            memo[at.size] = f(at)
        return memo[at.size]
    return g


def build_group(group, namespace):
    """``(streams, {image: lens}, {arm: (t, z)}, info)``."""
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

    base, cdm, axion = (build(c) for c in ("no_sub", "cdm", "axion"))
    target = gen.host_radius(base)
    factor = gen.match_factor(target, axion.kwargs_lens_list[2:])
    matched = build("axion", factor)
    h, radius = effective_radius(axion)
    twin = build("no_sub", (radius / h) ** 2)
    if abs(gen.host_radius(twin) - radius) > 1e-9:
        raise ValueError("smooth twin does not match the ring")
    for lens in (axion, cdm, matched, twin):
        same = all(lens.kwargs_lens_list[0][k] == base.kwargs_lens_list[0][k]
                   for k in ("e1", "e2", "center_x", "center_y"))
        if not same or lens.kwargs_source != base.kwargs_source \
                or lens.kwargs_lens_list[1] != base.kwargs_lens_list[1]:
            raise ValueError("unpaired realisation")

    rng = np.random.default_rng([865, 4, namespace, group])
    (t, z), (tc, zc) = population(axion), population(cdm)
    pop = {k: (t, v) for k, v in arms.vortex_arms(z, rng).items()}
    pop |= {k: (tc, v) for k, v in arms.cdm_arms(zc, rng).items()}
    field = {k: cached(lambda at, p=p: arms.deflect(*p, at)) for k, p in pop.items()}
    field |= {k: cached(lambda at, m=m: arms.multipoles(t, z, at, m))
              for k, m in arms.FIELDS.items()}
    lenses = {"no_sub": base, "twin": twin}
    for k in arms.IMAGES[2:]:
        host = matched if k.startswith("rm_") else cdm if k.startswith("cdm") else axion
        lenses[k] = with_field(host, field[k.removeprefix("rm_")])
    s = base.kwargs_source[0]
    info = {"group": group, "error": "", **streams, "half_length": float(np.abs(z).max()),
            "angle": float(np.angle(z[-1]) % np.pi), "source_x": float(s["center_x"]),
            "source_y": float(s["center_y"]), "n_cdm": len(tc),
            "host_radius": h, "einstein_radius": radius, "matched_radius": target,
            "matched_host_factor": float(factor), "twin_host_factor": float((radius / h) ** 2)}
    return streams, lenses, pop, info


def render_group(group, namespace):
    streams, lenses, pop, info = build_group(group, namespace)
    t = streams["exposure"]
    models = np.stack([gen.render_image_model(lenses[k]) for k in arms.IMAGES])
    fields = [noise_fields(namespace, group, d) for d in range(DRAWS)]
    counts = np.stack([[observe(m, t, f) for f in fields] for m in models])
    if not np.isfinite(models).all() or not np.isfinite(counts).all() or counts.max() > 65535:
        raise ValueError("non-finite image or count overflow")
    at = {k: i for i, k in enumerate(arms.IMAGES)}
    checks = []
    for k in arms.IMAGES:
        ref = "cdm_orig" if k.startswith("cdm") else "rm_orig" if k.startswith("rm_") else "orig"
        m, m0 = models[at[k]], models[at[ref]]
        row = {"group": group, "image": k, "flux": float(m.sum()), "peak": float(m.max()),
               "min": float(m.min()),
               "snr_vs_original": float(np.sqrt((signal_map(m, m0, t)[1] ** 2).sum()))}
        name = k.removeprefix("rm_")
        if name in pop:
            mass, z = pop[name]
            z0 = pop["cdm_orig" if name.startswith("cdm") else "orig"][1]
            row |= {"mass": float(mass.sum())} | {
                f"err_{a}": b for a, b in arms.invariant_errors(mass, z0, z).items()}
            row |= arms.geometry(mass, z)
        checks.append(row)
    return models.astype(np.float32), counts.astype(np.uint16), info, checks


def render_shard(job):
    out, namespace, groups = job
    path = out / f"groups_{groups[0]:04}.npz"
    if path.exists():
        return
    done, info, checks = [], [], []
    for g in groups:
        try:
            m, c, i, k = render_group(g, namespace)
            done.append((g, m, c, i["exposure"]))
            checks += k
        except Exception as e:  # recorded and reported, never replaced by another group
            i = {"group": g, "error": f"{type(e).__name__}: {e}"}
        info.append(i)
    part = path.with_suffix(".part")
    with open(part, "wb") as fh:
        np.savez_compressed(fh, groups=np.array([d[0] for d in done]),
                            models=np.array([d[1] for d in done]),
                            counts=np.array([d[2] for d in done]),
                            exposure=np.array([d[3] for d in done]),
                            info=json.dumps(info), checks=json.dumps(checks))
    part.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--namespace", type=int, required=True)
    p.add_argument("--groups", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--supersampling", type=int, default=1)
    a = p.parse_args()
    if a.supersampling != 1:  # as Phase 3: the generator fixes this at 1
        from lenstronomy.ImSim import image_model
        stock = image_model.ImageModel
        image_model.ImageModel = lambda *x, **k: stock(*x, **{**k, "kwargs_numerics": {
            "supersampling_factor": a.supersampling, "supersampling_convolution": False}})
    a.out.mkdir(parents=True, exist_ok=True)
    packages = gen.backend()[2]
    gen.backend()[0]("no_sub")  # creates colossus's cache folder before workers race for it
    (a.out / "render.json").write_text(json.dumps(
        {"namespace": [360, a.namespace], "groups": a.groups, "images": arms.IMAGES,
         "draws": DRAWS, "supersampling": a.supersampling, "packages": packages},
        indent=1) + "\n")
    ids = list(range(a.groups))
    jobs = [(a.out, a.namespace, ids[i:i + SHARD]) for i in range(0, a.groups, SHARD)]
    with ProcessPoolExecutor(a.workers) as pool:  # fork: the patch above reaches workers
        list(pool.map(render_shard, jobs))
    print("rendered", a.groups, "groups in", len(jobs), "files")


if __name__ == "__main__":
    main()
