"""Revision 2 of the control: 18 annuli whose surface density stays positive.

    python controls2.py <out.json> --namespace 8681 --groups 48     (pinned simulator environment)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import controls
import numpy as np
from fit_limit import FINE
from render import build, build_group, gen, population, with_field

FLOOR, STIFF = 0.05, 200.0  # lowest density as a share of the host's; penalty per unit below it


def fit_positive(lenses, info, exposure):
    controls.EDGES = FINE
    base, radius, host = lenses["no_sub"], info["einstein_radius"], info["host_radius"]
    real = gen.render_image_model(lenses["real"])
    want, noise = controls.rings(real), controls.ring_noise(real, exposure)
    t, z = population(info["axion"])
    own = np.histogram(np.abs(z), FINE, weights=t)[0]
    inside = controls.fractions(radius)
    own = own * (radius * (radius - host)) / (inside @ own)
    free = np.linalg.svd(inside[None])[2][1:]
    scale = own.sum()

    def mass(p):
        return own + scale * p @ free

    def residual(p):
        m = mass(p)
        image = gen.render_image_model(with_field(base, controls.annuli_field(m)))
        short = np.minimum((host + m / np.diff(FINE)) / host - FLOOR, 0)
        return np.concatenate([(controls.rings(image) - want) / noise, STIFF * short, 1e-3 * p])

    m = mass(controls.least_squares(residual, np.zeros(len(free)), steps=25))
    return real, noise, with_field(base, controls.annuli_field(m)), {
        "mass": m.tolist(), "own_mass": own.tolist(),
        "lowest_density": float((host + m / np.diff(FINE)).min()),
        "radius_error": abs(host + inside @ m / radius - radius)}


def measure(job):
    group, namespace = job
    try:
        streams, lenses, info = build_group(group, namespace)
        info["axion"], t = build(streams, "axion"), streams["exposure"]
        real, noise, lens, notes = fit_positive(lenses, info, t)
        row = {"group": group, "error": "", "half_length": info["half_length"], "exposure": t,
               "einstein_radius": info["einstein_radius"], "controls": {}}
        for name, c, extra in (("twin", lenses["twin"], {}), ("smear", lenses["smear"], {}),
                               ("positive", lens, notes)):
            image = gen.render_image_model(c)
            var = 2 * np.maximum(np.maximum(image, real), 0) / t + gen.NOMINAL_BACKGROUND_RMS**2
            d = controls.rings(image) - controls.rings(real)
            row["controls"][name] = extra | {
                "ring_snr": float(np.sqrt(((d / noise) ** 2).sum())),
                "pixel_snr": float(np.sqrt(((image - real) ** 2 / var).sum())),
                "light_ratio": float(image.sum() / real.sum())}
        return row
    except Exception as e:  # reported as a failure, never replaced
        return {"group": group, "error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--namespace", type=int, default=8681)
    p.add_argument("--groups", type=int, default=48)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    make, _, packages = gen.backend()
    make("no_sub")
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(measure, [(g, a.namespace) for g in range(a.groups)]))
    a.out.write_text(json.dumps({"namespace": [360, a.namespace], "packages": packages,
                                 "lenses": rows}) + "\n")
    print(len(rows), "lenses,", sum(bool(r["error"]) for r in rows), "failed",
          [r["error"] for r in rows if r["error"]][:2])
