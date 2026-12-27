"""Offline tests of the statistics, the decision rules and the scoring gate (no simulator)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
sys.path[:0] = [str(ANALYSIS), str(ANALYSIS.parents[2] / "src")]

from crossed import holm, summarise  # noqa: E402


def table(mean, rng, network=0.02, lens=0.12, cell=0.16, n=400):
    return (mean + network * rng.standard_normal((5, 1)) + lens * rng.standard_normal((1, n))
            + cell * rng.standard_normal((5, n)))


def test_interval_covers_networks_and_lenses_together():
    rng = np.random.default_rng(1)
    hit = [lo <= 0.3 <= hi for lo, hi in
           (summarise(table(0.3, rng, network=0.1, n=100))["ci95"] for _ in range(1000))]
    assert 0.92 < np.mean(hit) < 0.98


def test_identical_networks_reduce_to_the_lens_interval():
    d = np.tile(np.random.default_rng(2).standard_normal(200), (5, 1))
    s = summarise(d)
    assert s["se"] == pytest.approx(d[0].std(ddof=1) / 200**0.5, rel=1e-6)


def test_holm_matches_a_worked_example():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def arm(arrangement, vortex, rng):
    """Scores (lens, image, network) with the given mean contrasts."""
    from render_names import IMAGES
    v = np.zeros((400, len(IMAGES), 5))
    real = IMAGES.index("real")
    v[:, IMAGES.index("smear")] = v[:, real] - table(arrangement, rng).T
    v[:, IMAGES.index("twin")] = v[:, real] - table(vortex, rng).T
    return v


@pytest.mark.parametrize("arrangement, vortex, expected", [
    (0.0, 0.7, "no meaningful"),
    (-0.3, 0.7, "arrangement effect: real scores lower"),
    (0.3, 0.7, "arrangement effect: real scores higher"),
    (0.0, 0.0, "not assessable"),
    (0.0, -0.7, "not assessable"),
    (-0.2, 3.0, "small against the vortex response"),
    (-0.045, 0.12, "within 0.1 logits, but"),
])
def test_verdicts(arrangement, vortex, expected):
    pytest.importorskip("torch")
    from analyse import decide, summarise_arm
    rng = np.random.default_rng(3)
    arms = {str(i): summarise_arm(arm(arrangement, vortex, rng)) for i in range(4)}
    assert all(d["verdict"].startswith(expected) for d in decide(arms).values())


@pytest.mark.parametrize("arguments", [[], ["--protocol-url", "https://example.org/protocol"]])
def test_trained_networks_need_a_public_protocol(arguments, tmp_path):
    pytest.importorskip("torch")
    run = subprocess.run(
        [sys.executable, str(ANALYSIS / "score.py"), "--renders", str(tmp_path), "--data",
         str(tmp_path), "--out", str(tmp_path / "out"), *arguments], capture_output=True, text=True,
        env={**__import__("os").environ, "PYTHONPATH": str(ANALYSIS.parents[2] / "src")})
    assert run.returncode == 2 and "protocol-url" in run.stderr
    assert not (tmp_path / "out").exists()


def test_only_resnet_and_c4_are_corrected_together():
    pytest.importorskip("torch")
    from analyse import decide, summarise_arm
    from nets import ARMS, CONFIRMATORY, DESCRIPTIVE, EXPLORATORY, REPLICATION
    assert CONFIRMATORY == ("resnet_small_s4_ep60", "c4_equiv_matched_ep60")
    assert EXPLORATORY == ("hybrid_matched_256_ep60",)
    assert len(set(ARMS)) == len(ARMS) == len(CONFIRMATORY + REPLICATION + EXPLORATORY + DESCRIPTIVE) == 7
    rng = np.random.default_rng(4)
    arms = {a: summarise_arm(arm(m, 0.7, rng)) for a, m in zip(CONFIRMATORY, (-0.03, -0.05))}
    raw = [s["arrangement"]["p_differs"] for s in arms.values()]
    assert [d["holm_differs"] for d in decide(arms).values()] == holm(raw)
    assert [d["unadjusted_differs"] for d in decide(arms, family=False).values()] == raw


@pytest.mark.parametrize("main, link, expected", [
    (("no meaningful", "small against"), "no meaningful", "generalises"),
    (("no meaningful", "arrangement effect"), "no meaningful", "does not generalise"),
    (("no meaningful", "not assessable"), "no meaningful", "open"),
    (("no meaningful", "within 0.1 logits"), "no meaningful", "open"),
    (("no meaningful", "no meaningful"), "arrangement effect", "open: the CNN reference"),
    (("no meaningful", "no meaningful"), "not assessable", "generalises"),
])
def test_answer(main, link, expected):
    pytest.importorskip("torch")
    from analyse import answer
    got = answer({i: {"verdict": v} for i, v in enumerate(main)}, {"cnn": {"verdict": link}})
    assert got.startswith(expected)
