"""Tests for the #865 Phase 2 definitions."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import phase2  # noqa: E402

RNG = np.random.default_rng(0)
YY, XX = np.indices(phase2.SHAPE) - 74.5
RADIUS = np.hypot(YY, XX)
TWIN = 0.01 + np.exp(-((RADIUS - 25) / 4) ** 2) * (1.2 + np.sin(np.arctan2(YY, XX)))
CLUMP = 3 * np.exp(-((YY - 25) ** 2 + XX**2) / 18) - np.exp(-((YY - 20) ** 2 + XX**2) / 18)
MASK = np.abs(CLUMP) > 1
LABELS = phase2.strata(TWIN)
CONTROL = phase2.control_region(MASK, MASK, LABELS, 0)


def score(ig, delta):
    return phase2.metrics(ig, delta, TWIN * 100, [MASK] * 3, LABELS, CONTROL)


def test_radial_model_scores_exactly_one_on_delta_but_not_on_counts():
    """The trap: with a twin baseline, normalising by counts rewards a radial-only model."""
    w = RNG.normal(size=60)[phase2.RING_BINS]
    r = score(CLUMP * w, CLUMP)
    assert r["radial_enrichment_f50"] == pytest.approx(1)
    assert r["bright_enrichment_f50"] == pytest.approx(1)
    assert r["counts_enrichment_f50"] > 2


def test_unit_gradient_has_no_enrichment():
    r = score(CLUMP, CLUMP)
    assert r["enrichment_f50"] == pytest.approx(1)
    assert r["radial_enrichment_f50"] == pytest.approx(1)


def test_gradient_concentrated_on_the_clump_is_detected():
    # A fivefold gradient gives only about 1.2: the footprint is part of its own ring mean.
    assert score(CLUMP * (1 + 4 * MASK), CLUMP)["radial_enrichment_f50"] > 1.1


def test_signed_parts_add_up():
    ig = CLUMP * RNG.normal(size=CLUMP.shape)
    r = score(ig, CLUMP)
    assert r["signed_sum_f50"] + r["signed_outside_f50"] == pytest.approx(ig.sum())


def test_control_region_matches_strata_and_avoids_the_footprint():
    assert not (CONTROL & MASK).any()
    a, b = (np.bincount(LABELS[m], minlength=LABELS.max() + 1) for m in (MASK, CONTROL))
    free = np.bincount(LABELS[~MASK], minlength=LABELS.max() + 1)
    assert np.array_equal(b, np.minimum(a, free))


def test_strata_are_nested_in_the_ridge_bins():
    assert np.array_equal(LABELS // phase2.QUANTILES, phase2.RING_BINS)


def test_ring_spread_keeps_ring_totals_and_removes_the_clump():
    s = phase2.ring_spread(CLUMP, TWIN)
    b = phase2.BINS.ravel()
    assert np.allclose(np.bincount(b, s.ravel()), np.bincount(b, CLUMP.ravel()))
    assert np.abs(s).max() < np.abs(CLUMP).max() / 2


def test_radial_model_cannot_tell_signal_from_ring_spread():
    w = RNG.normal(size=60)[phase2.RING_BINS]
    assert (CLUMP * w).sum() == pytest.approx((phase2.ring_spread(CLUMP, TWIN) * w).sum())


def test_contrast_ig_equals_the_difference_of_two_logit_maps_and_is_complete():
    torch = pytest.importorskip("torch")
    from compute_twin_ig import contrast_ig

    from dlens.tools._saliency import integrated_gradients

    torch.manual_seed(0)

    class Net:
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 5), torch.nn.Tanh(),
                                    torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten(),
                                    torch.nn.Linear(16, 3)).eval()

        @staticmethod
        def normalise(x):
            return np.asarray(x, np.float32) / 2

    x, b = TWIN + CLUMP, TWIN
    got, info = contrast_ig(Net, x, b, 2, steps=64)
    one = [integrated_gradients(Net.model, Net.normalise(x), t, baseline=Net.normalise(b),
                                steps=64)[0] for t in (2, 0)]
    assert np.allclose(got, one[0] - one[1], atol=1e-6)
    assert abs(info["completeness_gap"]) < 1e-3
    assert info["score"] - info["baseline_score"] == pytest.approx(got.sum(), abs=1e-3)
