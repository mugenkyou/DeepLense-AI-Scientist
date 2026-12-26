"""Tests for the #865 Phase 3 definitions (no simulator, no checkpoints)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import angular_effect as ae  # noqa: E402
import summarize_phase3 as sp  # noqa: E402
from phase2 import BINS, RING_BINS, ring_spread  # noqa: E402

YY, XX = np.indices(BINS.shape) - 74.5
R = np.hypot(YY, XX)
SMOOTH = 0.01 + np.exp(-(((R - 25) / 4) ** 2)) * (1.2 + np.sin(np.arctan2(YY, XX)))
CLUMP = 0.3 * np.exp(-((YY - 25) ** 2 + XX**2) / 18)
MODELS = np.stack([SMOOTH, SMOOTH + CLUMP, SMOOTH + CLUMP[::-1]])
COUNTS = np.random.default_rng(0).poisson(1000 * np.stack([*MODELS, *MODELS[1:]])[:, None])
IMAGES = ae.images(MODELS, COUNTS, 1000.0, 0)


def rings(x, bins=BINS):
    return np.bincount(bins.ravel(), np.ravel(x))


@pytest.mark.parametrize("a, b, bins", [
    ("axion", "axion_rings", BINS), ("smeared", "smeared_rings", BINS),
    ("axion", "axion_rings3", RING_BINS), ("axion", "axion_uniform", BINS),
    ("axion_clean", "axion_rings_clean", BINS)])
def test_every_intervention_keeps_ring_totals_but_changes_the_image(a, b, bins):
    assert np.allclose(rings(IMAGES[a], bins), rings(IMAGES[b], bins))
    assert np.abs(IMAGES[a] - IMAGES[b]).max() > 10


def test_radial_model_has_zero_angular_effect_and_an_angular_model_does_not():
    w = np.random.default_rng(1).normal(size=60)[RING_BINS]
    diff = IMAGES["axion"] - IMAGES["axion_rings"]
    assert (w * diff).sum() == pytest.approx(0, abs=1e-8)
    assert (CLUMP * diff).sum() > 10


def test_general_spread_matches_phase2():
    assert np.allclose(ae.spread(CLUMP, SMOOTH, BINS), ring_spread(CLUMP, SMOOTH))


def test_light_with_rings_spread_is_never_negative():
    assert (SMOOTH + ring_spread(-0.9 * SMOOTH, SMOOTH)).min() >= 0


def rows(value):
    return [{"seed": s, "group": g, "draw": d, "axion": value(s, g) + d, "axion_rings": d}
            for s in range(5) for g in range(20) for d in range(4)]


def test_table_averages_draws_and_refuses_missing_rows():
    r = rows(lambda s, g: s + 10 * g)
    assert np.allclose(sp.table(r, "angular"), [[s + 10 * g for g in range(20)]
                                                for s in range(5)])
    with pytest.raises(SystemExit):
        sp.table(r[1:], "angular")


def test_shared_size_ignores_sign_but_not_agreement():
    rng = np.random.default_rng(2)
    common = rng.choice([-1.0, 1.0], 4000)
    assert sp.shared_size(np.tile(common, (5, 1)))["value"] == pytest.approx(1)
    assert abs(sp.shared_size(rng.normal(size=(5, 4000)))["value"]) < 0.2


@pytest.mark.parametrize("group, seed, want", [
    ((0.01, 0.2), (0.02, 0.1), "A"), ((-0.01, 0.2), (0.02, 0.1), "unresolved"),
    ((-0.05, 0.05), (-0.02, 0.09), "B"), ((-0.05, 0.05), (-0.02, 0.1), "unresolved"),
    ((0.01, 0.05), (0.01, 0.05), "A")])
def test_decision_rules(group, seed, want):
    assert sp.verdict({"group_ci95": group, "seed_ci95": seed}, "A", "B") == want
