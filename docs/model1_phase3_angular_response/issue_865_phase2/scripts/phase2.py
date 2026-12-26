"""Shared definitions for #865 Phase 2: Integrated Gradients from the smooth twin.

Phase 1's modules are imported, never edited. ``delta = x - baseline`` is the input
difference that IG multiplies by the path-averaged gradient. The footprint is where
``delta`` is large, so |IG| has to be compared with |delta|, not with the counts: a model
with one constant gradient would otherwise look localised.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT / "src", ROOT / "scripts" / "issue_865"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from common import (  # noqa: E402
    CLASSES,
    FOOTPRINTS,
    IG_GROUPS,
    MODELS,
    SHAPE,
    footprint_metrics,
    radial_bins,
)

#: (class, footprint signal, image, smooth twin). The first two are primary. no_sub is the
#: exact twin of a ring_matched image, so the last two are a replication.
PAIRS = (("cdm", "nominal", "cdm_nominal", "cdm_smooth_twin"),
         ("axion", "nominal", "axion_nominal", "axion_smooth_twin"),
         ("cdm", "ring_matched", "cdm_ring_matched", "no_sub"),
         ("axion", "ring_matched", "axion_ring_matched", "no_sub"))
#: twin: observed twin counts. held: x minus the noiseless substructure counts, so the noise
#: is identical at both ends. noise: twin draw 1 to twin draw 0, which holds no substructure.
BASELINES = ("twin", "held", "noise")
RING_BINS = radial_bins(width=3.0)  # the ridge baseline's own bins
BINS = radial_bins()
QUANTILES = 5


class Data:
    """Phase 1's renders for some groups, as floats (the counts are stored as uint16)."""

    def __init__(self, work: Path, groups=IG_GROUPS):
        self.groups = [int(g) for g in groups]
        with np.load(work / "renders.npz") as z:
            self.models = z["models"][self.groups]
            self.counts = z["counts"][self.groups].astype(float)
            self.exposure = z["exposure"][self.groups]

    def expected(self, n, pair):
        """Noiseless substructure counts, ``t (M_sub - M_twin)``."""
        return self.exposure[n] * (self.models[n, MODELS.index(pair[2])]
                                   - self.models[n, MODELS.index(pair[3])])

    def ends(self, n, pair, baseline, draw=0):
        """``(image, baseline image)`` in counts."""
        x = self.counts[n, MODELS.index(pair[2]), draw]
        twin = self.counts[n, MODELS.index(pair[3])]
        if baseline == "twin":
            return x, twin[draw]
        if baseline == "held":
            return x, x - self.expected(n, pair)
        if baseline == "noise":
            return twin[0], twin[1]
        raise ValueError(baseline)

    def twin_model(self, n, pair):
        return self.models[n, MODELS.index(pair[3])]


def strata(brightness) -> np.ndarray:
    """Labels of (3-pixel ring) x (brightness fifth within that ring)."""
    out = np.zeros(SHAPE, np.int64)
    light = np.ravel(brightness)
    for b in range(RING_BINS.max() + 1):
        i = np.flatnonzero(RING_BINS == b)
        rank = np.argsort(np.argsort(light[i], kind="stable"), kind="stable")
        out.flat[i] = b * QUANTILES + rank * QUANTILES // len(i)
    return out


def control_region(mask, avoid, labels, seed: int) -> np.ndarray:
    """As many pixels as ``mask`` in every stratum, at random, outside ``avoid``.

    A stratum with too few free pixels gives what it has, so the region can be smaller.
    """
    rng, out = np.random.default_rng(seed), np.zeros(mask.shape, bool)
    for s in np.unique(labels[mask]):
        free = np.flatnonzero((labels == s) & ~avoid & ~mask)
        out.flat[rng.permutation(free)[:int((mask & (labels == s)).sum())]] = True
    return out


def ring_spread(d, twin) -> np.ndarray:
    """``d`` with its angular structure removed: every 1-pixel ring keeps its total, spread
    in proportion to the twin's light. A model of ring means cannot tell the two apart."""
    b, n = BINS.ravel(), BINS.max() + 1
    total, light = np.bincount(b, np.ravel(d), n), np.bincount(b, np.ravel(twin), n)
    return twin * np.divide(total, light, out=np.zeros(n), where=light > 0)[BINS]


def metrics(ig, delta, counts, masks, labels, control) -> dict:
    """Scores of one map. ``radial_enrichment`` is 1 for every radial-only model."""
    row = {"total": float(ig.sum()), "abs_total": float(np.abs(ig).sum())}
    neg = np.clip(-ig, 0, None)
    for name, m in zip(FOOTPRINTS, masks):
        f = footprint_metrics(ig, delta, m, BINS)
        row |= {f"{k}_{name}": v for k, v in f.items()}
        row[f"negative_share_{name}"] = neg[m].sum() / neg.sum() if neg.any() else None
        row[f"bright_enrichment_{name}"] = footprint_metrics(
            ig, delta, m, labels)["radial_enrichment"]
        row[f"counts_enrichment_{name}"] = footprint_metrics(
            ig, counts, m, BINS)["radial_enrichment"]
        row[f"signed_outside_{name}"] = float(ig[~m].sum())
    c = footprint_metrics(ig, delta, control, BINS)
    row |= {"control_attr_share": c["attr_share"], "control_signed_sum": c["signed_sum"],
            "control_radial_enrichment": c["radial_enrichment"]}
    return row


def contrast_target(pair) -> int:
    return CLASSES.index(pair[0])
