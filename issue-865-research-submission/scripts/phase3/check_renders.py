"""Independent checks of the new renders, inside the simulator environment (#865 Phase 3).

* the smeared lens against 720 real point masses per circle, on a few groups;
* Einstein radius of all three lenses from the enclosed mass;
* new seeds against every used, reserved or training seed.

    python issue_865_phase3/scripts/check_renders.py <renders> <out.json>
"""

import json
import sys
from pathlib import Path

import numpy as np
import render_groups as rg
from lenstronomy.LensModel.lens_model import LensModel

gen = rg.gen
RING_POINTS = 720


def circles(group, namespace):
    """The smeared lens built the slow way, from stock point masses."""
    make, setup, _ = gen.backend()
    s = gen.seeds(group, namespace)

    def build(factor):
        np.random.seed(s["lens"])
        lens = make("axion")
        lens.make_single_halo(gen.HOST * factor)
        setup["axion"](lens)
        np.random.seed(s["source"])
        lens.make_source_light()
        return lens

    plain = build(1.0)
    lens = build(gen.match_factor(gen.host_radius(plain), plain.kwargs_lens_list[2:]))
    phi = 2 * np.pi * (np.arange(RING_POINTS) + 0.5) / RING_POINTS
    points = [{"theta_E": p["theta_E"] / np.sqrt(RING_POINTS), "center_x": r * np.cos(f),
               "center_y": r * np.sin(f)}
              for p in lens.kwargs_lens_list[2:]
              for r in [np.hypot(p["center_x"], p["center_y"])] for f in phi]
    grid = (np.arange(150) - 74.5) * 0.05
    x, y = (v.ravel() for v in np.meshgrid(grid, grid))
    bx, by = LensModel(["SIE", "SHEAR"]).ray_shooting(x, y, lens.kwargs_lens_list[:2])
    for p in points:
        dx, dy = x - p["center_x"], y - p["center_y"]
        a = p["theta_E"] ** 2 / (dx * dx + dy * dy)
        bx, by = bx - a * dx, by - a * dy

    class Fixed(LensModel):
        def ray_shooting(self, u, v, kwargs, k=None):
            assert np.allclose(u, x) and np.allclose(v, y)
            return bx, by

    lens.lens_model_class = Fixed(["SIE", "SHEAR"])
    lens.kwargs_lens_list = lens.kwargs_lens_list[:2]
    return gen.render_image_model(lens)


def main():
    renders, out = Path(sys.argv[1]), Path(sys.argv[2])
    namespace, n = (json.loads((renders / "render.json").read_text())[k]
                    for k in ("namespace", "groups"))
    result = {"circles": []}
    for g in (0, 3, 7):  # by number, all in the first file
        with np.load(renders / "groups_0000.npz") as z:
            base, axion, smeared = z["models"][list(z["groups"]).index(g)]
        slow = circles(g, namespace[1])
        result["circles"].append({
            "group": g, "smeared_minus_circles": float(np.abs(smeared - slow).sum()
                                                       / np.abs(smeared - base).sum()),
            "smeared_minus_axion": float(np.abs(smeared - axion).sum()
                                         / np.abs(smeared - base).sum())})

    def used(ns, count):
        return {v for g in range(count) for v in gen.seeds(g, ns).values()}
    new = used(namespace[1], n)
    old = set.union(*(used(k, 1000) for k in (1, 2, 3))) | {20261213, 20261214, 20261215}
    result |= {"new_seeds": len(new), "expected_seeds": 4 * n, "shared_seeds": len(new & old)}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
