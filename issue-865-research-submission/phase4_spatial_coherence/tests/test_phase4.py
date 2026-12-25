"""Tests of the Phase 4 invariants, scoring and decision rules (no simulator needed)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "scripts"), str(HERE.parent / "scripts" / "phase1")]

import arms  # noqa: E402

ANGLE = 0.7
LINE = np.linspace(-1.7, 1.7, 100) * np.exp(1j * ANGLE)
T = np.full(100, 5e-4)
VORTEX = arms.vortex_arms(LINE, np.random.default_rng(0))
RNG = np.random.default_rng(1)
CDM_T = RNG.uniform(1e-5, 1e-2, 25)
CDM_Z = RNG.uniform(0.25, 2, 25) * np.exp(1j * RNG.uniform(0, 2 * np.pi, 25))
CDM = arms.cdm_arms(CDM_Z, np.random.default_rng(2))
ALL = [(k, T, LINE, z) for k, z in VORTEX.items()] + [(k, CDM_T, CDM_Z, z) for k, z in CDM.items()]
GRID = (np.arange(150) - 74.5) * 0.05
AT = GRID + 1j * GRID[:, None]


@pytest.mark.parametrize("name, t, z0, z", ALL, ids=[a[0] for a in ALL])
def test_every_arm_keeps_each_radius_and_the_mass_inside_it(name, t, z0, z):
    assert len(z) == len(z0)
    err = arms.invariant_errors(t, z0, z)
    assert err["radius"] < 1e-12 and err["enclosed"] < 1e-12


def test_the_invariant_check_notices_a_moved_point():
    bad = LINE.copy()
    bad[3] *= 0.8
    err = arms.invariant_errors(T, LINE, bad)
    assert err["radius"] > 0.1 and err["enclosed"] > 0.005


def test_pair_arms_keep_the_centre_of_mass_and_change_the_order():
    for k, z in VORTEX.items():
        g = arms.geometry(T, z)
        assert k == "iid" or g["centroid"] < 1e-12, k
        if k == "orig" or k.startswith("rot"):
            assert g["order2"] == pytest.approx(1)
    order = {k: arms.geometry(T, z)["order2"] for k, z in VORTEX.items()}
    assert order["orig"] > order["wedge30"] > order["wedge60"] > order["disp"]
    assert order["disp"] < 0.05 and order["rearr0"] < 0.5
    assert arms.geometry(CDM_T, CDM["cdm_line"])["order2"] == pytest.approx(1)


def test_random_arms_differ_from_each_other():
    assert len({VORTEX[f"rearr{k}"].tobytes() for k in range(arms.K)}) == arms.K
    assert len({VORTEX[f"rot{k}"].tobytes() for k in range(arms.K)}) == arms.K


@pytest.mark.parametrize("name", [*VORTEX, *arms.FIELDS])
def test_mean_radial_deflection_is_the_enclosed_mass(name):
    n = 40000
    ring = np.exp(2j * np.pi * (np.arange(n) + 0.5) / n)
    r = np.unique(np.abs(LINE).round(12))
    for radius in ((r[20] + r[21]) / 2, 1.8):
        a = (arms.deflect(T, VORTEX[name], radius * ring) if name in VORTEX
             else arms.multipoles(T, LINE, radius * ring, arms.FIELDS[name]))
        want = T[np.abs(LINE) < radius].sum() / radius
        assert (a * ring.conj()).real.mean() == pytest.approx(want, rel=1e-3)


def test_multipoles_converge_to_the_points_inside_and_outside_them():
    keep = np.abs(LINE) > 0.8
    t, z, r = T[keep], LINE[keep], np.abs(AT)
    for region in (r < 0.7, r > 1.9):
        exact = arms.deflect(t, z, AT)[region]
        err = [np.abs(arms.multipoles(t, z, AT, range(0, m, 2))[region] - exact).max()
               for m in (2, 4, 20, 150)]
        assert err[0] > err[1] > err[2] > err[3] and err[3] < 1e-6 * err[0]


def test_a_population_that_is_not_a_line_is_refused():
    with pytest.raises(ValueError):
        arms.vortex_arms(CDM_Z, np.random.default_rng(0))


# --- scoring ----------------------------------------------------------------------- #

torch = pytest.importorskip("torch")
import analyse  # noqa: E402
import score  # noqa: E402
from common import SHAPE, load_ridge, radial_bins, ridge_scores  # noqa: E402,F401


class TinyNet:
    """Same interface as Phase 1's ``Net``: a Sequential that ends in a linear layer."""

    device = "cpu"

    def __init__(self, seed):
        torch.manual_seed(seed)
        self.model = torch.nn.Sequential(torch.nn.AvgPool2d(50), torch.nn.Flatten(),
                                         torch.nn.Linear(9, 3)).eval()

    def normalise(self, x):
        return (np.asarray(x, np.float32) - 18) / 44


def tiny_ridge():
    n = int(radial_bins(width=3.0).max()) + 1
    rng = np.random.default_rng(3)
    return {"bin_width": 3.0, "std": np.ones(n), "mean": np.zeros(n),
            "weights": rng.normal(size=(n + 1, 3))}


def test_scores_land_in_the_right_place():
    x = np.random.default_rng(4).poisson(20, (2, 3, 3, *SHAPE)).astype(np.float32)
    nets, ridge = [TinyNet(s) for s in range(2)], tiny_ridge()
    z, h = score.score(nets, ridge, x)
    assert z.shape == (2, 3, 3, 3, 3) and h.shape == (2, 3, 3, 2, 9)
    one = nets[1].model(torch.as_tensor(nets[1].normalise(x[1, 2, 0]))[None, None])
    assert np.allclose(z[1, 2, 0, 1], one.detach().numpy()[0], atol=1e-5)
    assert np.allclose(z[1, 0, 2, 2], ridge_scores(ridge, x[1, 0, 2][None])[0], rtol=1e-5)


def test_radial_light_ignores_angles():
    x = np.random.default_rng(5).random((1, 2, *SHAPE))
    x[0, 1] = np.rot90(x[0, 0])
    r = score.radial_light(x)
    assert np.allclose(r[0, 0], r[0, 1]) and r[0, 0].std() > 0


# --- analysis ---------------------------------------------------------------------- #

NI = len(analyse.IMAGES)


def logits(shift, groups=60):
    """Axion logit moved by ``shift`` on the rearranged images; noise shared by all images."""
    rng = np.random.default_rng(6)
    z = np.repeat(rng.normal(size=(groups, 1, 3, 6, 3)), NI, 1)
    for k in analyse.REARR:
        z[:, analyse.AT[k], ..., 2] += shift
    return z


@pytest.mark.parametrize("metric", ["log_odds", "axion_logit", "axion_minus_no_sub",
                                    "axion_minus_cdm"])
def test_every_logit_metric_recovers_a_known_shift(metric):
    t = analyse.table(analyse.METRICS[metric](logits(-0.4)), "rearranged")
    assert t.shape == (6, 60) and np.allclose(t, -0.4)
    assert np.allclose(analyse.table(analyse.METRICS[metric](logits(-0.4)), "rotated"), 0)


def test_log_odds_ignore_a_common_offset_but_the_raw_logit_does_not():
    z = logits(-0.4)
    moved = z + np.random.default_rng(7).normal(size=(*z.shape[:-1], 1))
    f, g = analyse.METRICS["log_odds"], analyse.METRICS["axion_logit"]
    assert np.allclose(f(z), f(moved)) and not np.allclose(g(z), g(moved))
    p = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    assert np.allclose(analyse.METRICS["probability"](z), p[..., 2])


def test_contrasts_name_real_images_and_the_parts_add_up():
    for plus, minus in analyse.CONTRASTS.values():
        assert set(plus + minus) <= set(analyse.IMAGES)
    f = np.random.default_rng(8).normal(size=(20, NI, 3, 5))
    parts = analyse.table(f, "fine_removed") + analyse.table(f, "quadrupole_removed")
    assert np.allclose(parts, analyse.table(f, "smeared"))


def test_shared_size_ignores_pixel_and_seed_noise():
    rng = np.random.default_rng(9)
    f = np.zeros((4000, NI, 3, 5))
    real = rng.choice([-0.5, 0.5], (4000, 1, 1))
    f[:, analyse.AT["rearr0"]] = rng.normal(size=(4000, 3, 1)) + rng.normal(size=(4000, 1, 5))
    assert abs(analyse.shared_square(f, ["rearr0"], "orig").mean()) < 0.05
    f[:, analyse.AT["rearr0"]] += real
    assert analyse.shared_square(f, ["rearr0"], "orig").mean() == pytest.approx(0.25, abs=0.06)


def test_held_out_r2_sees_signal_and_not_noise():
    x = np.random.default_rng(10).normal(size=(500, 5))
    assert analyse.cross_validated_r2(x, x[:, 0] * 2) > 0.95
    assert analyse.cross_validated_r2(x, np.random.default_rng(11).normal(size=500)) < 0.05


def test_out_of_distribution_flags_only_the_odd_arm():
    h = np.random.default_rng(12).normal(size=(600, NI, 2, 8))
    h[:, analyse.AT["disp"]] += 6
    r = analyse.out_of_distribution(h, np.ones(600, bool))
    assert r["disp"]["share_beyond_95"] > 0.99 and r["rearr0"]["share_beyond_95"] < 0.12


def s(mean, half=0.03):
    ci = [mean - half, mean + half]
    return {"mean": mean, "group_ci95": ci, "seed_ci95": ci}


@pytest.mark.parametrize("value, want", [
    (s(-0.3), "effect"), (s(-0.06), "small effect"), (s(0.0), "no meaningful effect"),
    (s(0.05, 0.2), "inconclusive"), (s(0.2, 0.25), "inconclusive")])
def test_verdict(value, want):
    assert analyse.verdict(value) == want


def results(main, fine=-0.2, other=None):
    other = main if other is None else other
    return ({"rearranged": s(main), "dispersed": s(other), "independent": s(main),
             "smeared": s(main), "fine_removed": s(fine), "quadrupole_removed": s(main - fine)},
            {"rearranged": s(main)}, {"rearranged": s(main)})


@pytest.mark.parametrize("args, want", [
    (results(-0.4), "yes, beyond"), (results(-0.4, fine=0.0), "only through"),
    (results(0.0), "no:"), (results(0.4), "predictions change, but away"),
    (results(-0.4, other=0.2), "inconclusive")])
def test_answer(args, want):
    assert analyse.decide(*args)["answer"].startswith(want)


def test_supersampled_sign_flip_makes_it_inconclusive():
    assert analyse.decide(*results(-0.4), ss3=s(0.1))["answer"] == "inconclusive"
