"""Offline tests: control geometry and the decision rule."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))


@pytest.fixture(scope="module")
def controls():
    pytest.importorskip("scipy")
    return importlib.import_module("controls")


def test_annuli_deflection_equals_enclosed_mass_over_radius(controls):
    mass = np.arange(1.0, 10)
    at = np.array([0.3, 0.8j, 1.6 + 0.1j, 5.0])
    got = controls.annuli_field(mass)(at)
    want = controls.fractions(np.abs(at)) @ mass / np.abs(at)
    assert np.abs(got) == pytest.approx(want)
    assert np.angle(got) == pytest.approx(np.angle(at))
    assert abs(got[-1]) == pytest.approx(mass.sum() / 5)


def test_ring_means_see_no_angular_structure(controls):
    image = np.random.default_rng(0).random((150, 150))
    assert controls.rings(image) == pytest.approx(controls.rings(np.rot90(image)))


def test_least_squares_reaches_a_known_minimum(controls):
    got = controls.least_squares(lambda p: np.array([p[0] - 2, 3 * (p[1] + 1), p[0] * p[1] + 2]),
                                 np.zeros(2), steps=30)
    assert got == pytest.approx([2, -1], abs=1e-3)


@pytest.mark.parametrize("mean, expected", [(0.0, "no meaningful"), (0.4, "responds"),
                                            (-0.4, "scores the vortex lower")])
def test_verdict(mean, expected):
    pytest.importorskip("scipy")
    from analyse import verdict
    from crossed import summarise
    rng = np.random.default_rng(1)
    d = mean + 0.02 * rng.standard_normal((5, 1)) + 0.2 * rng.standard_normal((5, 300))
    assert verdict(summarise(d), summarise(d - mean + 0.7)).startswith(expected)
    assert verdict(summarise(d), summarise(d - mean)).startswith("not assessable")


@pytest.mark.parametrize("long, expected", [(0.0, "confirmed"), (0.9, "not confirmed"), (-0.9, "not confirmed")])
def test_length_test(long, expected):
    pytest.importorskip("scipy")
    from analyse import length_test
    rng = np.random.default_rng(2)
    length = np.repeat([0.1, 1.0, 2.0], 100)
    network = 1 + 0.15 * rng.standard_normal((5, 1))
    d = network * np.repeat([1.7, 1.0, long], 100) + 0.2 * rng.standard_normal((5, 300))
    assert length_test(d, length)["verdict"].startswith(expected)
    assert length_test(d - 1.7, length)["verdict"].startswith("not assessable")
