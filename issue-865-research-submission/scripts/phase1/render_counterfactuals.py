"""Render the noiseless images behind the #360 benchmark, plus smooth twins (#865).

Runs in the pinned simulator environment (``sandbox/Dockerfile``), like
``gen_model1_distribution_shift.py``, whose seeding, ring matching and noise code it
imports. For each group it renders seven noiseless models (``common.MODELS``):

* no_sub, and cdm and axion in the ``nominal`` and ``ring_matched`` conditions;
* a *smooth twin* of nominal cdm and axion: no substructure, but a host heavy enough to
  give the same effective Einstein radius. ``nominal - twin`` is local structure and
  ``twin - no_sub`` is ring growth. The twin of ``ring_matched`` is no_sub itself.

Draw 0 of the counts uses the benchmark's own noise stream and must equal the benchmark
file; draws 1-3 are fresh noise at the same exposure. ``pairing.json`` records which
simulation inputs are equal across the classes of a group.

    python scripts/issue_865/render_counterfactuals.py <benchmark> <out> [--groups 100]
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]

import gen_model1_distribution_shift as gen  # noqa: E402
from common import MODELS, SUBS, file_sha256  # noqa: E402

DRAWS = 4


def effective_radius(lens):
    """R solving R = h + enclosed(R) / R: the relation ``ring_matched`` is built on."""
    h, points = gen.host_radius(lens), lens.kwargs_lens_list[2:]
    r = h
    for _ in range(50):
        new = (h + np.sqrt(h * h + 4 * gen.enclosed(r, points))) / 2
        if abs(new - r) < 1e-12:
            return h, new
        r = new
    raise ValueError("effective radius did not converge")


def render_group(args):
    bench, group, namespace = args
    make, setup, _ = gen.backend()
    streams = gen.seeds(group, namespace)
    exposure = 10 ** np.random.RandomState(streams["observation"]).uniform(3, 3.5)
    streams["exposure"] = exposure

    def build(label, factor=1.0):
        np.random.seed(streams["lens"])
        lens = make(label)
        lens.make_single_halo(gen.HOST * factor)
        setup[label](lens)
        np.random.seed(streams["source"])
        lens.make_source_light()
        return lens

    lenses = {"no_sub": build("no_sub")}
    target = gen.host_radius(lenses["no_sub"])
    radii = {}
    for c in SUBS:
        nominal = lenses[f"{c}_nominal"] = build(c)
        points = nominal.kwargs_lens_list[2:]
        lenses[f"{c}_ring_matched"] = build(c, gen.match_factor(target, points))
        h, r = effective_radius(nominal)
        radii[c] = r
        # Shear averages out of host_radius, so it scales as sqrt(host mass).
        twin = lenses[f"{c}_smooth_twin"] = build("no_sub", (r / h) ** 2)
        if abs(gen.host_radius(twin) - r) > 1e-9:
            raise ValueError("smooth twin does not match the ring")

    models, counts, noise = [], [], {}
    for name in MODELS:
        lens = lenses[name]
        np.random.seed(streams["observation"])
        lens.simple_sim()
        model = gen.render_image_model(lens)
        if not np.array_equal(model, lens.image_model):
            raise ValueError("render_image_model differs from simple_sim")
        noise[name] = lens.bkg
        draws = [lens.image_real]
        if not name.endswith("smooth_twin"):
            label, _, condition = name.rpartition("_") if name != "no_sub" else (name, "", "")
            if name.endswith("ring_matched"):
                label, condition = name[: -len("_ring_matched")], "ring_matched"
            saved = np.load(bench / f"{group:03}_{label}_{condition or 'nominal'}.npy")
            if not np.array_equal(saved, lens.image_real.astype(np.float32)):
                raise ValueError(f"{name}: counts differ from the benchmark file")
        for k in range(1, DRAWS):
            np.random.seed(np.random.SeedSequence([865, namespace, group, k]).generate_state(4))
            draws.append(gen.noisy_counts(model, exposure))
        models.append(model)
        counts.append(np.stack(draws).astype(np.uint16))
        if np.stack(draws).max() > 65535:
            raise ValueError("counts overflow uint16")

    base = lenses["no_sub"]
    audit = {"group": group, "exposure": exposure, "target_radius": target}
    for name in MODELS[1:]:
        lens = lenses[name]
        host, ref = lens.kwargs_lens_list[0], base.kwargs_lens_list[0]
        audit[name] = {
            "source_equal": lens.kwargs_source == base.kwargs_source,
            "shear_equal": lens.kwargs_lens_list[1] == base.kwargs_lens_list[1],
            "host_shape_equal": all(host[k] == ref[k]
                                    for k in ("e1", "e2", "center_x", "center_y")),
            "host_theta_E_equal": host["theta_E"] == ref["theta_E"],
            "host_mass_factor": lens.main_halo_mass / gen.HOST,
            "n_point_masses": len(lens.kwargs_lens_list) - 2,
            "background_noise_equal": bool(np.array_equal(noise[name], noise["no_sub"])),
            "background_noise_corr": float(np.corrcoef(
                noise[name].ravel(), noise["no_sub"].ravel())[0, 1]),
        }
    for c in SUBS:
        audit[f"{c}_nominal"]["effective_radius"] = radii[c]
    audit["host_kwargs"] = {k: float(v) for k, v in base.kwargs_lens_list[0].items()}
    audit["shear_kwargs"] = {k: float(v) for k, v in base.kwargs_lens_list[1].items()}
    audit["source_kwargs"] = {k: float(v) for k, v in base.kwargs_source[0].items()}
    return np.stack(models), np.stack(counts), audit


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("benchmark", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--groups", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if (a.output / "renders.npz").exists():
        raise SystemExit(f"{a.output}/renders.npz already exists")
    manifest = json.loads((a.benchmark / "manifest.json").read_text())
    namespace = manifest["namespace"][1]
    a.output.mkdir(parents=True, exist_ok=True)
    gen.backend()[0]("no_sub")  # creates colossus's cache folder before workers race for it
    jobs = [(a.benchmark, g, namespace) for g in range(a.groups)]
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(render_group, jobs))
    np.savez_compressed(a.output / "renders.npz",
                        models=np.stack([r[0] for r in results]),
                        counts=np.stack([r[1] for r in results]),
                        exposure=np.array([r[2]["exposure"] for r in results]),
                        names=np.array(MODELS))
    info = {"namespace": manifest["namespace"], "packages": gen.backend()[2],
            "generator_sha256": file_sha256(gen.__file__),
            "benchmark_manifest_sha256": file_sha256(a.benchmark / "manifest.json"),
            "renders_match_benchmark": True, "groups": [r[2] for r in results]}
    (a.output / "pairing.json").write_text(json.dumps(info, indent=1, default=lambda o: o.item()) + "\n")
    print(f"rendered {len(results)} groups; every benchmark image reproduced exactly")


if __name__ == "__main__":
    main()
