"""Offline tests of the statistics, the decision rules and the scoring gate (no simulator).

    python -m pytest research/substructure_sensitivity/tests
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as student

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


def test_interval_follows_the_formulas_of_the_protocol():
    d = table(0.3, np.random.default_rng(5), n=50)
    m, n = d.mean(), d.shape[1]
    a, b = n * d.mean(1).var(ddof=1), 5 * d.mean(0).var(ddof=1)
    e = ((d - d.mean(1, keepdims=True) - d.mean(0) + m) ** 2).sum() / (4 * (n - 1))
    e = min(e, a, b)
    se = ((a + b - e) / (5 * n)) ** 0.5
    df = max(4, (a + b - e) ** 2 / (a**2 / 4 + b**2 / (n - 1) + e**2 / (4 * (n - 1))))
    s = summarise(d, margin=0.1)
    assert (s["mean"], s["se"], s["df"]) == pytest.approx((m, se, df))
    assert s["ci95"] == pytest.approx([m - student.ppf(0.975, df) * se, m + student.ppf(0.975, df) * se])
    assert s["p_within_margin"] == pytest.approx(
        max(student.sf((m + 0.1) / se, df), student.sf((0.1 - m) / se, df)))
    assert s["p_differs"] == pytest.approx(2 * student.sf(abs(m) / se, df))


def test_degrees_of_freedom_never_fall_below_four():
    d = np.arange(5.0)[:, None] + 1e-6 * np.random.default_rng(6).standard_normal((5, 300))
    assert summarise(d)["df"] == pytest.approx(4)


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
    (0.6, 3.0, "arrangement effect: real scores higher"),
    (-0.6, 3.0, "arrangement effect: real scores lower"),
])
def test_verdicts(arrangement, vortex, expected):
    pytest.importorskip("torch")
    from analyse import decide, summarise_arm
    rng = np.random.default_rng(3)
    arms = {str(i): summarise_arm(arm(arrangement, vortex, rng)) for i in range(4)}
    assert all(d["verdict"].startswith(expected) for d in decide(arms).values())


@pytest.mark.parametrize("sign", [1, -1])
def test_arrangement_effect_needs_15_percent_of_the_vortex_response(sign):
    pytest.importorskip("torch")
    from analyse import decide, summarise_arm
    from render_names import IMAGES

    def verdict(vortex):
        rng = np.random.default_rng(10)
        v = 0.01 * rng.standard_normal((400, len(IMAGES), 5))
        v[:, IMAGES.index("smear")] -= sign * (0.35 + np.array([-0.2, -0.1, 0, 0.1, 0.2]))
        v[:, IMAGES.index("twin")] -= vortex
        decision = decide({"a": summarise_arm(v)})["a"]
        assert decision["holm_differs"] < 0.05 < decision["holm_within_share"]  # the older conditions
        return decision["verdict"]

    assert verdict(3.0) == "inconclusive"  # 0.35 is below 15% of 3.0
    assert verdict(2.0).startswith("arrangement effect")  # and above 15% of 2.0


@pytest.mark.parametrize("arguments", [
    [], ["--protocol-url", ""], ["--protocol-url", "https://example.org/protocol"],
    ["--protocol-url", "https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865"]])
def test_trained_networks_need_a_public_protocol(arguments, tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    import score
    monkeypatch.setattr(sys, "argv", ["score.py", "--renders", str(tmp_path), "--data",
                                      str(tmp_path), "--out", str(tmp_path / "out"), *arguments])
    with pytest.raises(SystemExit) as stop:
        score.main()
    assert stop.value.code == 2 and "protocol-url" in capsys.readouterr().err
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
    (("no meaningful", "arrangement effect"), "no meaningful", "does not generalise to both architectures: arrangement effect in arm1"),
    (("no meaningful", "not assessable"), "no meaningful", "open: not settled for arm1"),
    (("no meaningful", "within 0.1 logits"), "no meaningful", "open"),
    (("no meaningful", "no meaningful"), "arrangement effect", "open: arrangement effect in the CNN reference cnn"),
    (("no meaningful", "no meaningful"), "not assessable", "generalises"),
])
def test_answer(main, link, expected):
    pytest.importorskip("torch")
    from analyse import answer
    got = answer({f"arm{i}": {"verdict": v} for i, v in enumerate(main)}, {"cnn": {"verdict": link}})
    assert got.startswith(expected)


LENGTH = np.repeat([0.1, 1.0, 2.0], 100)


def by_group(short, middle, long, rng, network=0.15):
    """(network, lens) responses with the given mean per length group."""
    scale = 1 + network * rng.standard_normal((5, 1))
    return scale * np.repeat([short, middle, long], 100) + 0.2 * rng.standard_normal((5, 300))


@pytest.mark.parametrize("long, expected", [
    (0.0, "confirmed"), (0.1, "confirmed"), (-0.1, "confirmed"),
    (0.9, "above threshold: "), (-0.9, "above threshold: "),
    (0.26, "inconclusive"), (-0.26, "inconclusive")])
def test_length_test(long, expected):
    pytest.importorskip("torch")
    from analyse import length_test
    d = by_group(1.7, 1.0, long, np.random.default_rng(2))
    got = length_test(d, LENGTH)
    assert got["verdict"].startswith(expected)
    if expected.startswith("above"):
        assert got["verdict"].endswith("positive" if long > 0 else "negative")
    assert got["long"]["ci95"] == pytest.approx(summarise(d[:, 200:])["ci95"])
    assert length_test(d - 1.7, LENGTH)["verdict"].startswith("not assessable")


def test_length_test_follows_the_formulas_of_the_protocol():
    pytest.importorskip("torch")
    from analyse import length_test
    d = by_group(1.7, 1.0, 0.2, np.random.default_rng(7))
    short, long = d[:, :100], d[:, 200:]
    p = {}
    for sign in (1, -1):
        x = sign * long.mean(1) + 0.15 * short.mean(1)
        se = (x.var(ddof=1) / 5 + long.mean(0).var(ddof=1) / 100
              + 0.15**2 * short.mean(0).var(ddof=1) / 100) ** 0.5
        p[sign] = student.sf(x.mean() / se, 4), student.sf(-x.mean() / se, 4)
    got = length_test(d, LENGTH)
    assert got["p_confirmed"] == pytest.approx(max(p[1][0], p[-1][0]))
    assert got["p_above_negative"] == pytest.approx(p[1][1])  # -long - 0.15 short > 0
    assert got["p_above_positive"] == pytest.approx(p[-1][1])  # long - 0.15 short > 0


def test_length_outcomes_exclude_each_other():
    pytest.importorskip("torch")
    from analyse import length_test
    rng, seen = np.random.default_rng(8), set()
    for long in np.linspace(-0.6, 0.6, 121):
        got = length_test(by_group(1.7, 1.0, long, rng, 0.05), LENGTH)
        passed = [got[k] < 0.05 for k in ("p_confirmed", "p_above_positive", "p_above_negative")]
        assert sum(passed) <= 1
        name = got["verdict"].split(":")[0]
        assert name == ("confirmed" if passed[0] else "above threshold" if any(passed) else "inconclusive")
        seen.add(name)
    assert seen == {"confirmed", "above threshold", "inconclusive"}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_an_undefined_interval_fails_both_gates():
    pytest.importorskip("torch")
    from analyse import decide, length_test, summarise_arm
    from render_names import IMAGES
    assert decide({"a": summarise_arm(np.zeros((300, len(IMAGES), 5)))})["a"]["verdict"].startswith(
        "not assessable")
    assert length_test(np.zeros((5, 300)), LENGTH)["verdict"].startswith("not assessable")


def test_analysis_uses_the_right_networks_and_lengths(tmp_path, monkeypatch):
    """Every arm gets its own response, so a wrong column or length group changes the result."""
    pytest.importorskip("torch")
    import analyse
    from nets import ARMS, REFERENCE
    from render_names import IMAGES
    rng = np.random.default_rng(9)
    names = [[a, s] for a in ARMS for s in range(5)] + [["ridge", None]]
    odds = np.zeros((300, len(IMAGES), 3, len(names)))
    vortex = {a: 1.0 + i for i, a in enumerate(ARMS)}
    for i, (a, s) in enumerate(names):
        full = 0.5 if a == "ridge" else vortex[a] + 0.02 * s
        size = np.select([LENGTH < 0.25, LENGTH < 1.8], [full, full / 2], 0)
        bend = np.where(LENGTH < 0.5, 5.0, 0.0)  # must not enter Study A
        noise = 0.05 * rng.standard_normal((300, len(IMAGES), 3))
        odds[..., i] = noise
        odds[:, IMAGES.index("real"), :, i] += size[:, None]
        odds[:, IMAGES.index("smear"), :, i] += (size - bend)[:, None]
    logits = np.zeros((*odds.shape, 3))
    logits[..., 2] = odds + np.log(2)  # axion log-odds equal ``odds``
    np.savez(tmp_path / "groups_0000.npz", logits=logits, half_length=LENGTH)
    meta = {"trained": False, "protocol_url": None, "commit": "c", "uncommitted": "",
            "failed_lenses": [], "networks": names, "render": {"groups": 300}}
    (tmp_path / "score.json").write_text(json.dumps(meta))
    monkeypatch.setattr(sys, "argv", ["analyse.py", str(tmp_path), str(tmp_path / "out.json")])
    analyse.main()
    out = json.loads((tmp_path / "out.json").read_text())

    def near(x):
        return pytest.approx(x, abs=0.03)

    a, b = out["study_a"], out["study_b"]
    assert a["n_lenses"] == 200
    for k in ARMS:  # half the lenses respond with half the size, the others not at all
        assert a["arms"][k]["vortex"]["mean"] == near((vortex[k] + 0.04) / 4)
        assert a["arms"][k]["arrangement"]["mean"] == near(0)
    assert a["answer"] == "generalises to ResNet and C4"
    assert (b["short"]["mean"], b["long"]["mean"]) == (near(vortex[REFERENCE] + 0.04), near(0))
    assert b["verdict"].startswith("confirmed")
    assert b["real_minus_smeared"]["short"]["mean"] == near(5)
    assert b["real_minus_smeared"]["long"]["mean"] == near(0)
    assert b["ridge"]["short"]["vortex"]["mean"] == near(0.5)
    assert set(out["descriptive_by_length"]) == set(ARMS[:4])
    for k, rows in out["descriptive_by_length"].items():
        assert sum(r["n_lenses"] for r in rows) == 300
        assert rows[1]["vortex"]["mean"] == near(vortex[k] + 0.04)
        assert "verdict" not in json.dumps(rows)

    meta["render"]["groups"] = 301
    (tmp_path / "score.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="incomplete"):
        analyse.main()


@pytest.mark.parametrize("failed, missing, stops", [(5, 0, False), (6, 0, True), (0, 1, True)])
def test_scoring_stops_on_missing_or_too_many_failed_lenses(failed, missing, stops, tmp_path):
    pytest.importorskip("torch")
    from score import failed_lenses
    info = [{"group": g, "error": "x" if g < failed else ""} for g in range(100 - missing)]
    np.savez(tmp_path / "groups_0000.npz", info=json.dumps(info))
    if stops:
        with pytest.raises(SystemExit):
            failed_lenses(tmp_path, 100)
    else:
        assert len(failed_lenses(tmp_path, 100)) == failed


def test_a_file_with_another_digest_is_refused(tmp_path):
    pytest.importorskip("torch")
    from nets import REFERENCE, Net, checkpoint_path
    path = checkpoint_path(tmp_path, REFERENCE, 0)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"something else")
    with pytest.raises(ValueError, match="unexpected SHA-256"):
        Net(tmp_path, REFERENCE, 0)


def test_protocol_lists_the_digests_the_loader_requires():
    pytest.importorskip("torch")
    from nets import DIGESTS, RIDGE_SHA256
    text = (ANALYSIS.parent / "COMBINED_PROTOCOL.md").read_text(encoding="utf-8")
    listed = {(a, s): h for a, s, h in re.findall(r"^\| `(\w+)` \| (\d) \| `([0-9a-f]{64})` \|$", text, re.M)}
    assert listed == {(a, s): h for a, seeds in DIGESTS.items() for s, h in seeds.items()}
    assert len(listed) == 35 and RIDGE_SHA256 in text
