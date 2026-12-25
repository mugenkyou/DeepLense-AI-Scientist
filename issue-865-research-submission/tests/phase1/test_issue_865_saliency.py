"""Maths behind the #865 saliency investigation (scripts/issue_865)."""

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "issue_865"
sys.path.insert(0, str(SCRIPTS))
try:
    import common
finally:
    sys.path.remove(str(SCRIPTS))

from dlens.tools._rank_validity import spearman_rho  # noqa: E402
from dlens.tools._saliency import annulus_mask, annulus_share  # noqa: E402

BINS = common.radial_bins()


@pytest.fixture
def x():
    return np.random.default_rng(0).poisson(5, common.SHAPE).astype(float)


@pytest.fixture
def signal():
    rng = np.random.default_rng(1)
    smooth = rng.random(common.SHAPE)
    return common.signal_map(smooth + 0.3 * rng.normal(size=common.SHAPE), smooth, 1000.0)


def ridge(rng):
    n = common.radial_bins(width=3.0).max() + 1
    return {"weights": rng.normal(size=(n + 1, 3)), "mean": rng.random(n),
            "std": rng.random(n) + 0.5, "bin_width": np.array(3.0)}


def test_ridge_weights_match_the_evaluator(x):
    from scripts.eval_model1_distribution_shift import predict_radial_ridge
    r = ridge(np.random.default_rng(2))
    assert np.allclose(common.ridge_scores(r, x[None]), predict_radial_ridge(r, x[None])[2])


def test_ridge_ig_is_complete_and_has_radial_enrichment_one(x):
    r = ridge(np.random.default_rng(3))
    ig = x * common.ridge_pixel_weights(r)[1]
    gap = common.ridge_scores(r, x[None])[0, 1] - common.ridge_scores(r, 0 * x[None])[0, 1]
    assert ig.sum() == pytest.approx(gap)
    mask = np.random.default_rng(4).random(common.SHAPE) < 0.02
    m = common.footprint_metrics(ig, x, mask, BINS)
    assert m["radial_enrichment"] == pytest.approx(1)
    assert m["enrichment"] != pytest.approx(1, abs=1e-3)  # plain enrichment is not a null


def test_annulus_metric_ignores_where_on_the_ring_attribution_sits(x):
    ring = annulus_mask(common.SHAPE, 25.6, 5.0)
    a = np.random.default_rng(5).normal(size=common.SHAPE)
    b = a.copy()
    b[ring] = np.random.default_rng(6).permutation(a[ring])
    assert annulus_share(a, ring)["share"] == pytest.approx(annulus_share(b, ring)["share"])


def test_angular_template_cannot_see_the_radial_profile(x, signal):
    w = common.angular_template(*signal, BINS)
    assert abs(np.bincount(BINS.ravel(), w.ravel())).max() < 1e-9 * np.abs(w).sum()
    radial = np.random.default_rng(7).random(BINS.max() + 1)[BINS]
    assert abs((w * radial).sum()) < 1e-9 * np.abs(w).sum()


def test_power_footprint_is_minimal():
    s = np.array([[3.0, -4.0], [0.0, 0.5]])
    assert common.power_footprint(s, 0.5).tolist() == [[False, True], [False, False]]
    assert common.power_footprint(s, 0.8).tolist() == [[True, True], [False, False]]
    assert common.power_footprint(np.eye(2), 1.0).sum() == 2
    with pytest.raises(ValueError):
        common.power_footprint(np.zeros((2, 2)), 0.5)
    with pytest.raises(ValueError):
        common.power_footprint(s, 0)


def test_footprint_metrics_signed_and_empty_maps(x):
    mask = np.zeros(common.SHAPE, bool)
    mask[10:20, 10:20] = True
    a = np.where(mask, -1.0, 1.0) * x
    m = common.footprint_metrics(a, x, mask, BINS)
    assert m["signed_sum"] == pytest.approx(-x[mask].sum())
    assert m["positive_share"] == 0
    assert m["enrichment"] == pytest.approx(1)  # |a| = x
    empty = common.footprint_metrics(0 * x, x, mask, BINS)
    assert empty["enrichment"] is None and empty["radial_enrichment"] is None


def test_scramble_keeps_every_radial_bin(x):
    y = common.scramble(x, BINS, np.random.default_rng(8))
    assert not np.array_equal(x, y)
    for b in (0, 5, 40, BINS.max()):
        assert np.array_equal(np.sort(x[BINS == b]), np.sort(y[BINS == b]))


def test_d4_is_the_whole_group_and_inverts(x):
    assert len({common.d4(x, k).tobytes() for k in range(8)}) == 8
    assert all(np.array_equal(common.d4_inverse(common.d4(x, k), k), x) for k in range(8))


def test_spearman_matches_the_repository():
    rng = np.random.default_rng(9)
    a, b = rng.integers(0, 6, 80), rng.integers(0, 6, 80)
    assert common.spearman(a, b) == pytest.approx(spearman_rho(a.tolist(), b.tolist()))
    assert np.isnan(common.spearman(np.ones(4), np.arange(4)))


def test_auc_counts_ties_as_half():
    assert common.auc([1, 2], [0, 1]) == pytest.approx(0.875)
    assert common.auc([1], [1]) == 0.5


def test_group_bootstrap_brackets_the_mean_and_is_seeded():
    v = np.random.default_rng(10).normal(3, 1, 200)
    lo, hi = common.group_bootstrap(v)
    assert lo < v.mean() < hi and [lo, hi] == common.group_bootstrap(v)


def test_deletion_curve_ends_and_order():
    pytest.importorskip("torch")
    sys.path.insert(0, str(SCRIPTS))
    try:
        from deletion_insertion import STEPS, area, curve_images
    finally:
        sys.path.remove(str(SCRIPTS))
    x = np.arange(200, dtype=np.float32).reshape(10, 20)
    deleted, inserted = curve_images(x, x)
    assert np.array_equal(deleted[0], x) and not deleted[-1].any()
    assert np.array_equal(inserted[-1], x) and not inserted[0].any()
    assert np.array_equal(deleted + inserted, np.repeat(x[None], STEPS + 1, 0))
    assert deleted[1].max() < x.max() and inserted[1].max() == x.max()  # brightest first
    assert area(np.linspace(1, 0, STEPS + 1)) == pytest.approx(0.5)


def test_toy_figure_quoted_in_the_issue():
    pytest.importorskip("torch")
    sys.path.insert(0, str(SCRIPTS))
    try:
        from verify_radial_baseline import toy
    finally:
        sys.path.remove(str(SCRIPTS))
    assert round(toy()["ig_over_input"], 4) == 1.0617
