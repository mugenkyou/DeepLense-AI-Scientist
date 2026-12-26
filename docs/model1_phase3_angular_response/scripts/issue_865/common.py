"""Shared maths and data access for the #865 saliency investigation (NumPy only).

Array convention: maps and images are ``(150, 150)``; ``x`` is raw counts, so
``x - baseline`` is ``x`` itself for the blank (zero-count) baseline and dividing by the
training std changes no ratio below.
"""

from __future__ import annotations

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

SHAPE = (150, 150)
CLASSES = ("no_sub", "cdm", "axion")
SUBS = ("cdm", "axion")
SEEDS = (0, 1, 2, 3, 4)
PIXEL = 0.05
HALFWIDTHS = (0.25, 0.5)
#: Index of each noiseless model rendered by ``render_counterfactuals.py``.
MODELS = ("no_sub", "cdm_nominal", "cdm_ring_matched", "cdm_smooth_twin",
          "axion_nominal", "axion_ring_matched", "axion_smooth_twin")
#: Groups for the Integrated Gradients experiments: chosen by ID, never by output.
IG_GROUPS = tuple(sorted({*range(0, 100, 4), 0, 50, 99}))
D4_GROUPS = (0, 20, 40, 50, 60, 80, 99)
FOOTPRINTS = ("f50", "f80", "top5")
BACKGROUND_RMS = 0.01

RESULTS = Path(__file__).resolve().parents[2] / "docs" / "issue_865_saliency"


def file_sha256(path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def radial_bins(shape=SHAPE, width: float = 1.0) -> np.ndarray:
    """Radial bin index of each pixel, with the ridge baseline's centre and rule."""
    h, w = shape
    yy, xx = np.indices(shape, dtype=np.float64)
    r = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2)
    return (r // width).astype(np.int64)


def signal_map(model_sub, model_smooth, exposure):
    """``(D, S)``: expected count difference, and the same in units of pixel noise.

    ``noisy_counts`` draws Poisson noise twice and adds background of rms 0.01 per unit
    exposure, so the count variance is about ``2 t M + (0.01 t)**2``.
    """
    d = exposure * (np.asarray(model_sub, float) - np.asarray(model_smooth, float))
    var = (2 * exposure * np.maximum(np.maximum(model_sub, model_smooth), 0)
           + (BACKGROUND_RMS * exposure) ** 2)
    return d, d / np.sqrt(var)


def power_footprint(s, fraction: float) -> np.ndarray:
    """The fewest pixels that together hold ``fraction`` of ``sum(s**2)``."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    p = np.asarray(s, float).ravel() ** 2
    total = p.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("no substructure signal")
    order = np.argsort(-p, kind="stable")
    n = int(np.searchsorted(np.cumsum(p[order]), fraction * total * (1 - 1e-12))) + 1
    mask = np.zeros(p.size, bool)
    mask[order[:n]] = True
    return mask.reshape(np.shape(s))


def footprints(s) -> dict[str, np.ndarray]:
    a = np.abs(s)
    return {"f50": power_footprint(s, 0.5), "f80": power_footprint(s, 0.8),
            "top5": a >= np.quantile(a, 0.95)}


def radial_expectation(attribution, x, bins) -> np.ndarray:
    """|attribution| spread, inside each radial bin, in proportion to the input."""
    a, light, b = np.abs(attribution).ravel(), np.abs(x).ravel(), np.ravel(bins)
    n = int(b.max()) + 1
    num = np.bincount(b, a, n)
    den = np.bincount(b, light, n)
    rate = np.divide(num, den, out=np.zeros(n), where=den > 0)
    return (light * rate[b]).reshape(np.shape(attribution))


def footprint_metrics(attribution, x, mask, bins) -> dict[str, float | None]:
    """Attribution on ``mask``: magnitude, enrichment, radially controlled, signed.

    ``enrichment`` is the attribution share over the input share. ``radial_enrichment``
    is the attribution over what the map's own radial profile and the input predict
    there; it is exactly 1 for every model that only sees radial means.
    """
    a = np.asarray(attribution, float)
    x = np.asarray(x, float)
    mag = np.abs(a)
    share = mag[mask].sum() / mag.sum() if mag.sum() > 0 else None
    light = np.abs(x)[mask].sum() / np.abs(x).sum() if np.abs(x).sum() > 0 else None
    expected = radial_expectation(a, x, bins)[mask].sum()
    pos = a.clip(min=0)
    return {
        "attr_share": share,
        "input_share": light,
        "enrichment": share / light if share is not None and light else None,
        "radial_enrichment": mag[mask].sum() / expected if expected > 0 else None,
        "signed_sum": float(a[mask].sum()),
        "positive_share": pos[mask].sum() / pos.sum() if pos.sum() > 0 else None,
    }


def angular_template(d, s, bins) -> np.ndarray:
    """Matched-filter weights for the signal, with every radial-bin mean removed.

    ``sum(weights * x)`` therefore ignores the radial profile of ``x`` completely.
    """
    d, s = np.asarray(d, float), np.asarray(s, float)
    w = np.divide(s * s, d, out=np.zeros_like(d), where=d != 0)  # d / variance
    b = np.ravel(bins)
    n = int(b.max()) + 1
    mean = np.bincount(b, w.ravel(), n) / np.maximum(np.bincount(b, minlength=n), 1)
    return w - mean[b].reshape(w.shape)


def scramble(x, bins, rng) -> np.ndarray:
    """Shuffle pixel values inside each radial bin."""
    out = np.array(x)
    flat, b = out.ravel(), np.ravel(bins)
    order = np.argsort(b, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(b[order])) + 1):
        flat[idx] = flat[rng.permutation(idx)]
    return flat.reshape(np.shape(x))


def d4(x, k: int) -> np.ndarray:
    """Element ``k`` of D4 on the last two axes: ``k % 4`` turns, then a flip if k > 3."""
    y = np.rot90(x, k % 4, axes=(-2, -1))
    return y[..., ::-1] if k >= 4 else y


def d4_inverse(y, k: int) -> np.ndarray:
    x = y[..., ::-1] if k >= 4 else y
    return np.rot90(x, -(k % 4), axes=(-2, -1))


def spearman(a, b) -> float:
    """Spearman's rho with average ranks; the repository's version is pure Python."""
    def rank(v):
        _, inv, n = np.unique(v, return_inverse=True, return_counts=True)
        end = np.cumsum(n)
        return (end - (n - 1) / 2)[inv]
    ra, rb = rank(np.ravel(a)), rank(np.ravel(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def auc(pos, neg) -> float:
    """Probability that a positive scores above a negative (ties count half)."""
    pos, neg = np.ravel(pos), np.sort(np.ravel(neg))
    lo = np.searchsorted(neg, pos, "left")
    hi = np.searchsorted(neg, pos, "right")
    return float((lo + hi).mean() / 2 / neg.size)


def group_bootstrap(values, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% percentile interval of the mean, resampling groups (axis 0)."""
    v = np.asarray(values, float)
    idx = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    return [float(q) for q in np.quantile(v[idx].mean(axis=1), [0.025, 0.975])]


# --- data -------------------------------------------------------------------------- #


def load_benchmark(bench: Path):
    """``(rows, load)``: manifest rows by (group, label, condition), and a checked loader."""
    manifest = json.loads((bench / "manifest.json").read_text())
    rows = {(r["group"], r["label"], r["condition"]): r for r in manifest["images"]}

    def load(group, label, condition):
        r = rows[group, label, condition]
        if file_sha256(bench / r["path"]) != r["sha256"]:
            raise ValueError(f"{r['path']}: SHA-256 does not match the manifest")
        return np.load(bench / r["path"]).astype(np.float32)

    return manifest, rows, load


def ring_radius(rows, group) -> float:
    return rows[group, "cdm", "ring_matched"]["target"]


def load_ridge(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def ridge_pixel_weights(ridge) -> np.ndarray:
    """``(3, H, W)``: gradient of each ridge score, ``w_b / (sigma_b n_b)``."""
    bins = radial_bins(width=float(ridge["bin_width"]))
    n = np.bincount(bins.ravel()).astype(float)
    per_bin = ridge["weights"][: len(n)] / (ridge["std"] * n)[:, None]
    return np.moveaxis(per_bin[bins], -1, 0)


def ridge_scores(ridge, images) -> np.ndarray:
    """Ridge outputs for ``(N, H, W)`` raw images."""
    w = ridge_pixel_weights(ridge).reshape(3, -1)
    n = len(ridge["std"])
    offset = ridge["weights"][n] - (ridge["mean"] / ridge["std"]) @ ridge["weights"][:n]
    return np.asarray(images, float).reshape(len(images), -1) @ w.T + offset


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        out = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow({k: f"{v:.6g}" if isinstance(v, (float, np.floating)) else v
                          for k, v in r.items()})


def read_csv(path: Path) -> list[dict]:
    def cast(v):
        if v == "":
            return None
        try:
            return float(v)
        except ValueError:
            return v
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: cast(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n", encoding="utf-8",
                    newline="\n")
