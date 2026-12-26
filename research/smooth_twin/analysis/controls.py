"""Fit smooth controls to the radial light of a lens with a vortex. Images only, no network.

    python controls.py <out.json> --namespace 8680 --groups 48     (pinned simulator environment)

See ``CONTROL_DESIGN.md`` for the candidates and the acceptance criteria, fixed beforehand.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
from render import build, build_group, gen, population, with_field

EDGES = np.array([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2.25, 3.0])
CONTROLS = ("twin", "smear", "slope", "annuli")
PULL = 0.03  # weak pull of the annuli towards the vortex's own radial mass
_yy, _xx = np.indices((150, 150))
RING = (np.hypot(_yy - 74.5, _xx - 74.5) // 3).astype(int).ravel()
AREA = np.bincount(RING)


def rings(image):
    return np.bincount(RING, np.ravel(image)) / AREA


def ring_noise(model, exposure):
    """Noise of each ring mean, per unit exposure (``noisy_counts``: two Poisson-like draws)."""
    var = 2 * np.maximum(model, 0) / exposure + gen.NOMINAL_BACKGROUND_RMS**2
    return np.sqrt(np.bincount(RING, var.ravel())) / AREA


def fractions(r):
    """Share of each annulus's mass inside ``r``; constant mass per unit radius within it."""
    r = np.asarray(r, float)[..., None]
    return ((r - EDGES[:-1]) / np.diff(EDGES)).clip(0, 1)


def annuli_field(mass):
    def field(at):
        r2 = at.real**2 + at.imag**2
        return fractions(np.sqrt(r2)) @ mass * at / r2
    return field


def power_law(base, slope, radius):
    """The host as an elliptical power law whose circular mean deflection at ``radius`` is ``radius``."""
    from lenstronomy.LensModel.lens_model import LensModel

    host = {k: base.kwargs_lens_list[0][k] for k in ("theta_E", "e1", "e2", "center_x", "center_y")}
    a = np.arange(512) * (2 * np.pi / 512)
    x, y = radius * np.cos(a), radius * np.sin(a)
    model = LensModel(["EPL", "SHEAR"])

    def mean(theta):
        kw = [{**host, "theta_E": theta, "gamma": slope}, base.kwargs_lens_list[1]]
        ax, ay = model.alpha(x, y, kw)
        return float(np.mean(x * ax + y * ay)) / radius
    # The shear averages to zero and the power law scales as theta**(slope - 1).
    theta = host["theta_E"] * (radius / mean(host["theta_E"])) ** (1 / (slope - 1))
    lens = copy(base)
    lens.lens_model_class = model
    lens.kwargs_lens_list = [{**host, "theta_E": theta, "gamma": slope}, base.kwargs_lens_list[1]]
    return lens, mean(theta)


def least_squares(residual, x, steps=6, h=1e-3):
    """Damped Gauss-Newton with forward differences."""
    r, damping = residual(x), 1e-3
    for _ in range(steps):
        jac = np.stack([(residual(x + h * e) - r) / h for e in np.eye(len(x))], 1)
        for _ in range(5):
            a = jac.T @ jac
            step = np.linalg.solve(a + damping * np.diag(np.diag(a) + 1e-9), -jac.T @ r)
            new = residual(x + step)
            if new @ new < r @ r:
                break
            damping *= 10
        else:
            return x
        gain = 1 - (new @ new) / (r @ r)
        x, r, damping = x + step, new, damping / 10
        if gain < 1e-3:
            break
    return x


def fit_controls(lenses, info, exposure):
    """``{name: (lens, notes)}`` for the four candidates."""
    base, radius = lenses["no_sub"], info["einstein_radius"]
    real = gen.render_image_model(lenses["real"])
    want, noise = rings(real), ring_noise(real, exposure)

    def mismatch(lens):
        return (rings(gen.render_image_model(lens)) - want) / noise

    slope = least_squares(lambda p: mismatch(power_law(base, p[0].clip(1.3, 2.8), radius)[0]),
                          np.array([2.0]))[0].clip(1.3, 2.8)
    fitted, achieved = power_law(base, slope, radius)
    out = {"twin": (lenses["twin"], {}), "smear": (lenses["smear"], {}),
           "slope": (fitted, {"slope": float(slope), "radius_error": abs(achieved - radius)})}

    # Annulus masses are the vortex's own plus a change that keeps the mass inside the ring.
    t, z = population(info["axion"])
    own = np.histogram(np.abs(z), EDGES, weights=t)[0]
    inside = fractions(radius)
    own = own * (radius * (radius - info["host_radius"])) / (inside @ own)
    free = np.linalg.svd(inside[None])[2][1:]  # directions with no mass change inside the ring

    def lens_of(p):
        return with_field(base, annuli_field(own + p @ free))

    scale = own.sum()
    p = least_squares(lambda p: np.append(mismatch(lens_of(p * scale)), PULL * p / 0.1),
                      np.zeros(len(free))) * scale
    mass = own + p @ free
    # Surface density times 2r: the isothermal host gives a constant, each annulus mass / width.
    density = info["host_radius"] + mass / np.diff(EDGES)
    out["annuli"] = (lens_of(p), {
        "mass": mass.tolist(), "own_mass": own.tolist(), "lowest_density": float(density.min()),
        "radius_error": abs(info["host_radius"] + inside @ mass / radius - radius)})
    return real, noise, out


def measure(job):
    group, namespace = job
    try:
        streams, lenses, info = build_group(group, namespace)
        info["axion"] = build(streams, "axion")
        t = streams["exposure"]
        real, noise, controls = fit_controls(lenses, info, t)
        row = {"group": group, "error": "", "half_length": info["half_length"], "exposure": t,
               "einstein_radius": info["einstein_radius"], "controls": {}}
        for name, (lens, notes) in controls.items():
            image = gen.render_image_model(lens)
            var = 2 * np.maximum(np.maximum(image, real), 0) / t + gen.NOMINAL_BACKGROUND_RMS**2
            d = rings(image) - rings(real)
            row["controls"][name] = notes | {
                "ring_snr": float(np.sqrt(((d / noise) ** 2).sum())),
                "pixel_snr": float(np.sqrt(((image - real) ** 2 / var).sum())),
                "light_ratio": float(image.sum() / real.sum()),
                "rings": rings(image).tolist()}
        row["rings_real"] = rings(real).tolist()
        return row
    except Exception as e:  # reported as a failure, never replaced
        return {"group": group, "error": f"{type(e).__name__}: {e}"}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--namespace", type=int, default=8680)
    p.add_argument("--groups", type=int, default=48)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    make, _, packages = gen.backend()
    make("no_sub")
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(measure, [(g, a.namespace) for g in range(a.groups)]))
    a.out.write_text(json.dumps({"namespace": [360, a.namespace], "packages": packages,
                                 "lenses": rows}) + "\n")
    print(len(rows), "lenses", sum(bool(r["error"]) for r in rows), "failed",
          [r["error"] for r in rows if r["error"]][:2])


if __name__ == "__main__":
    main()
