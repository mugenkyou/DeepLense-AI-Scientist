"""Paired Phase 4 lenses: real vortex, smeared vortex, smooth twin (pinned simulator environment).

Per lens, four images share the source, shear, host shape, exposure and noise random numbers:

* ``no_sub``  the simulator's lens without substructure;
* ``twin``    no substructure, host heavier so the Einstein radius equals that of ``real``;
* ``real``    the simulator's axion vortex, 100 equal point masses on a line;
* ``smear``   the same masses spread evenly around circles of the same radii.

Geometry, seeding rule, noise and deflection code follow Phase 4 of #865
(branch ``research/issue-865-spatial-coherence``, commit fee9a61), so a Phase 4 lens rendered here
is bit-identical to the stored one (``check_render_parity.py``).

    python render.py <out> --namespace 8670 --groups 40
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_model1_distribution_shift as gen  # noqa: E402
from render_names import IMAGES  # noqa: E402

DRAWS, SHARD = 2, 10


def noise_fields(namespace, group, draw):
    rng = np.random.default_rng([865, 4, namespace, group, draw])
    return rng.standard_normal((150, 150)), rng.standard_normal((150, 150)), rng.random((150, 150))


def observe(model, exposure, fields):
    """``gen.noisy_counts`` with given random numbers, so two images differ only by signal."""
    a, b, u = fields
    rate = exposure * (model + np.sqrt(np.abs(model) / exposure) * a
                       + gen.NOMINAL_BACKGROUND_RMS * b)
    return poisson.ppf(u, rate.clip(min=0))


def population(lens):
    """``(t, z)``: squared Einstein radius and complex position of each point mass."""
    p = lens.kwargs_lens_list[2:]
    return (np.array([q["theta_E"] for q in p]) ** 2,
            np.array([complex(q["center_x"], q["center_y"]) for q in p]))


def deflect(t, z, at):
    """Complex deflection of point masses at the positions ``at``."""
    out = np.zeros(np.shape(at), complex)
    for i in range(0, len(z), 25):
        d = np.asarray(at)[..., None] - z[i:i + 25]
        out += (t[i:i + 25] * d / (d.real**2 + d.imag**2)).sum(-1)
    return out


def smeared(t, z, at):
    """Deflection of the same masses spread around their circles: enclosed mass over radius."""
    order = np.argsort(np.abs(z))
    inner = np.append(0, np.cumsum(t[order] * (1 + 0j)))
    k = np.searchsorted(np.abs(z)[order], np.abs(at))
    return (inner[k] / at).conj()


def with_field(lens, field):
    """``lens`` with its point masses replaced by a deflection field."""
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


def effective_radius(lens):
    """``(h, R)``: host radius, and R solving R = h + enclosed(R) / R."""
    h, points = gen.host_radius(lens), lens.kwargs_lens_list[2:]
    r = h
    for _ in range(50):
        new = (h + np.sqrt(h * h + 4 * gen.enclosed(r, points))) / 2
        if abs(new - r) < 1e-12:
            return h, new
        r = new
    raise ValueError("effective radius did not converge")


def build(streams, label, factor=1.0):
    make, setup, _ = gen.backend()
    np.random.seed(streams["lens"])
    lens = make(label)
    lens.make_single_halo(gen.HOST * factor)
    setup[label](lens)
    np.random.seed(streams["source"])
    lens.make_source_light()
    return lens


def group_streams(group, namespace):
    streams = gen.seeds(group, namespace)
    streams["exposure"] = 10 ** np.random.RandomState(streams["observation"]).uniform(3, 3.5)
    return streams


def build_group(group, namespace):
    """``(streams, {image: lens}, info)``."""
    streams = group_streams(group, namespace)
    base, axion = build(streams, "no_sub"), build(streams, "axion")
    h, radius = effective_radius(axion)
    twin = build(streams, "no_sub", (radius / h) ** 2)
    if abs(gen.host_radius(twin) - radius) > 1e-9:
        raise ValueError("smooth twin does not match the ring")
    for lens in (axion, twin):
        same = all(lens.kwargs_lens_list[0][k] == base.kwargs_lens_list[0][k]
                   for k in ("e1", "e2", "center_x", "center_y"))
        if not same or lens.kwargs_source != base.kwargs_source \
                or lens.kwargs_lens_list[1] != base.kwargs_lens_list[1]:
            raise ValueError("unpaired realisation")
    t, z = population(axion)
    lenses = {"no_sub": base, "twin": twin,
              "real": with_field(axion, lambda at: deflect(t, z, at)),
              "smear": with_field(axion, lambda at: smeared(t, z, at))}
    info = {"group": group, "error": "", **streams, "half_length": float(np.abs(z).max()),
            "angle": float(np.angle(z[-1]) % np.pi), "host_radius": h,
            "einstein_radius": radius, "twin_host_factor": float((radius / h) ** 2)}
    return streams, lenses, info


def render_group(group, namespace):
    streams, lenses, info = build_group(group, namespace)
    t = streams["exposure"]
    models = np.stack([gen.render_image_model(lenses[k]) for k in IMAGES])
    fields = [noise_fields(namespace, group, d) for d in range(DRAWS)]
    counts = np.stack([[observe(m, t, f) for f in fields] for m in models])
    if not np.isfinite(models).all() or not np.isfinite(counts).all() or counts.max() > 65535:
        raise ValueError("non-finite image or count overflow")
    return models.astype(np.float32), counts.astype(np.uint16), info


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
        except Exception as e:  # recorded and reported, never replaced by another lens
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
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    make, _, packages = gen.backend()
    make("no_sub")  # creates colossus's cache folder before workers race for it
    (a.out / "render.json").write_text(json.dumps(
        {"namespace": [360, a.namespace], "groups": a.groups, "images": IMAGES,
         "draws": DRAWS, "packages": packages}, indent=1) + "\n")
    ids = list(range(a.groups))
    jobs = [(a.out, a.namespace, ids[i:i + SHARD]) for i in range(0, a.groups, SHARD)]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(render_shard, jobs))
    print("rendered", a.groups, "groups in", len(jobs), "files")


if __name__ == "__main__":
    main()
