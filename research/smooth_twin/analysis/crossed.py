"""Statistics for a table of paired differences, networks (rows) by lenses (columns).

Every network of an architecture scores the same lenses, so neither rows nor cells are
independent samples. ``summarise`` treats both seeds and lenses as random (two-way crossed
layout, one value per cell) and gives one interval that covers both.
"""

import numpy as np
from scipy.stats import t as student


def summarise(d, margin=0.1, alpha=0.05):
    d = np.asarray(d, float)
    s, n = d.shape
    if s < 2 or n < 2:
        raise ValueError("need at least two networks and two lenses")
    mean, rows, cols = d.mean(), d.mean(1), d.mean(0)
    a = n * ((rows - mean) ** 2).sum() / (s - 1)
    b = s * ((cols - mean) ** 2).sum() / (n - 1)
    e = ((d - rows[:, None] - cols + mean) ** 2).sum() / ((s - 1) * (n - 1))
    # Var(mean) = (A + B - E) / sn. When E exceeds A or B the estimate would drop below what a
    # single factor implies, so E is capped: the interval is then conservative.
    e_used = min(e, a, b)
    v = a + b - e_used
    df = v**2 / (a**2 / (s - 1) + b**2 / (n - 1) + e_used**2 / ((s - 1) * (n - 1)))
    df = max(df, s - 1)
    se = np.sqrt(v / (s * n))
    half = student.ppf(1 - alpha / 2, df) * se

    def p_above(x):  # one-sided p-value of H0: effect <= x
        return float(student.sf((mean - x) / se, df))

    return {"n_networks": s, "n_lenses": n, "mean": float(mean), "se": float(se), "df": float(df),
            "ci95": [float(mean - half), float(mean + half)],
            "per_network": [float(x) for x in rows], "lens_sd": float(cols.std(ddof=1)),
            "p_differs": float(2 * student.sf(abs(mean) / se, df)),
            "p_within_margin": max(p_above(-margin), 1 - p_above(margin)),
            "variance": {"network": float((a - e) / n), "lens": float((b - e) / s),
                         "cell": float(e)}}


def holm(p):
    """Holm-adjusted p-values, in the order given."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1)
    out = np.empty(len(p))
    out[order] = adjusted
    return [float(x) for x in out]
