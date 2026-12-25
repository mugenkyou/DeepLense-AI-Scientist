"""Independent checks of the Phase 4 renders, in the simulator environment.

* every point arm against stock lenstronomy ``POINT_MASS`` lenses, for a few groups;
* the smeared arm against Phase 3's own ``smear``, and ``quad`` against 720 real points
  per circle, weighted by ``1 + 2 cos 2(phi - phi0)``;
* nominal classes against the untouched simulator lens;
* the mean radial deflection on the Einstein circle, by sampling the field;
* the noise against ``gen.noisy_counts``;
* seeds against every used, reserved or training seed.

    python check_physics.py <renders> <out.json>
"""

import json
import sys
from copy import copy
from pathlib import Path

import numpy as np
import render
from lenstronomy.LensModel.lens_model import LensModel

arms, gen = render.arms, render.gen
GROUPS = range(6)


def stock(lens, t, z):
    lens = copy(lens)
    lens.lens_model_class = LensModel(["SIE", "SHEAR"] + ["POINT_MASS"] * len(t))
    lens.kwargs_lens_list = lens.kwargs_lens_list[:2] + [
        {"theta_E": np.sqrt(a), "center_x": b.real, "center_y": b.imag} for a, b in zip(t, z)]
    return gen.render_image_model(lens)


def phase3_smear(lens, t, z):
    """Phase 3's formula: enclosed mass over radius."""
    r, order = np.sort(np.abs(z)), np.argsort(np.abs(z))
    mass = np.append(0, np.cumsum(t[order]))
    return render.with_field(lens, lambda at: mass[np.searchsorted(r, np.abs(at))]
                             * at / np.abs(at) ** 2)


def quad_circles(lens, t, z, n=720):
    phi = 2 * np.pi * (np.arange(n) + 0.5) / n
    weight = (1 + 2 * np.cos(2 * (phi - np.angle(z[-1])))) / n
    zz = np.concatenate([np.abs(q) * np.exp(1j * phi) for q in z[len(z) // 2:]])
    tt = np.concatenate([2 * a * weight for a in t[len(z) // 2:]])  # a pair per circle
    return render.with_field(lens, lambda at: arms.deflect(tt, zz, at))


def difference(a, b, scale):
    return float(np.abs(a - b).sum() / np.abs(scale).sum())


def main():
    renders, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((renders / "render.json").read_text())
    namespace = cfg["namespace"][1]
    at = {k: i for i, k in enumerate(arms.IMAGES)}
    with np.load(renders / "groups_0000.npz") as f:
        saved, ids = f["models"], list(f["groups"])
    result = {"groups": list(GROUPS), "point_arms_vs_stock": 0.0, "classes_vs_simulator": 0.0,
              "smear_vs_phase3": 0.0, "quad_vs_circles": 0.0, "mean_radial_deflection": 0.0}

    def worst(key, value):
        result[key] = max(result[key], value)
    ring = np.exp(2j * np.pi * (np.arange(20000) + 0.5) / 20000)
    for g in GROUPS:
        streams, lenses, pop, info = render.build_group(g, namespace)
        image = saved[ids.index(g)].astype(float)
        added = image[at["orig"]] - image[at["twin"]]
        for k, (t, z) in pop.items():
            worst("point_arms_vs_stock", difference(stock(lenses[k], t, z), image[at[k]], added))
        t, z = pop["orig"]
        worst("smear_vs_phase3", difference(
            gen.render_image_model(phase3_smear(lenses["orig"], t, z)), image[at["smear"]], added))
        if g < 2:
            worst("quad_vs_circles", difference(gen.render_image_model(
                quad_circles(lenses["orig"], t, z)), image[at["quad"]], added))
        make, setup, _ = gen.backend()
        for label, k in (("no_sub", "no_sub"), ("cdm", "cdm_orig"), ("axion", "orig")):
            np.random.seed(streams["lens"])
            lens = make(label)
            lens.make_single_halo(gen.HOST)
            setup[label](lens)
            np.random.seed(streams["source"])
            lens.make_source_light()
            worst("classes_vs_simulator", difference(
                gen.render_image_model(lens), image[at[k]], added))
        # Gauss: the mean radial deflection at R is the enclosed mass over R in every arm.
        r = np.unique(np.abs(z).round(12))
        gap = np.append(r, 9)
        edge = np.append(0, r)
        n = int(np.argmax(np.where(edge < 2.5, np.minimum(gap, 2.5) - edge, 0)))
        radius = (edge[n] + min(gap[n], 2.5)) / 2
        for k in arms.VORTEX + tuple(arms.FIELDS):
            a = (arms.deflect(*pop[k], radius * ring) if k in pop
                 else arms.multipoles(t, z, radius * ring, arms.FIELDS[k]))
            want = t[np.abs(z) < radius].sum() / radius
            worst("mean_radial_deflection", float(abs((a * ring.conj()).real.mean() - want)
                                                  / max(want, t.sum() / 10)))
    # Noise: same mean and variance as the simulator's own function, pixel by pixel.
    m, t = saved[0, at["orig"]].astype(float), 2000.0
    rng = np.random.default_rng(0)
    np.random.seed(0)
    ours = np.array([render.observe(m, t, (rng.standard_normal(m.shape), rng.standard_normal(
        m.shape), rng.random(m.shape))) for _ in range(300)])
    theirs = np.array([gen.noisy_counts(m, t) for _ in range(300)])
    bright = m > 0.05
    result["noise"] = {
        "mean_ratio": float(ours[:, bright].mean() / theirs[:, bright].mean()),
        "variance_ratio": float(ours[:, bright].var(0).mean() / theirs[:, bright].var(0).mean()),
        "dark_mean": [float(x[:, ~bright].mean()) for x in (ours, theirs)],
        "dark_variance": [float(x[:, ~bright].var(0).mean()) for x in (ours, theirs)]}

    def used(ns, count):
        return {v for g in range(count) for v in gen.seeds(g, ns).values()}
    new = used(namespace, cfg["groups"])
    old = set.union(*(used(k, 1000) for k in (1, 2, 3, 865)), {20261213, 20261214, 20261215})
    if namespace != 8660:
        old |= used(8660, 1000)
    result |= {"new_seeds": len(new), "expected_seeds": 4 * cfg["groups"],
               "shared_seeds": len(new & old)}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
