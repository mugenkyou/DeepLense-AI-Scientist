"""How uneven is the mass of the ``positive`` control? From saved fits: no image, no network.

    python annular_density.py ../results/pilot2_controls.json ../results/annular_density.json ../figures/annular_density.png
    python annular_density.py <renders of render_matched.py> <out.json> <out.png>

Density is the circular mean of the surface density as a multiple of the host's at the same radius:
1 is the host alone. It is constant inside an annulus. "vortex" is the vortex's own mass in the same annuli.
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

EDGES = np.array([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2.25, 3.0])
FINE = np.sort(np.append(EDGES, (EDGES[1:] + EDGES[:-1]) / 2))  # as in fit_limit.py
FLOOR = 0.05  # as in controls2.py
BACKGROUND = 0.01  # gen.NOMINAL_BACKGROUND_RMS


def fits(source):
    """Fitted lenses with L >= 0.5, from the pilot file or from a folder of renders."""
    if source.is_dir():
        rows = [r for f in sorted(source.glob("groups_*.npz")) for r in json.loads(str(np.load(f)["info"]))]
        return [r for r in rows if "mass" in r]
    rows = [r for r in json.loads(source.read_text())["lenses"] if not r["error"] and r["half_length"] >= 0.5]
    return [r | r["controls"]["positive"] for r in rows]


def density(row, key):
    """Density in each annulus. The host radius follows from R = h + M(R) / R."""
    radius, own = row["einstein_radius"], np.array(row["own_mass"])
    inside = ((radius - FINE[:-1]) / np.diff(FINE)).clip(0, 1)
    host = radius - inside @ own / radius
    return 1 + np.array(row[key]) / np.diff(FINE) / host


def describe(x):
    x = np.asarray(x)
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": x.size, "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "median": float(q[2]), "q05": float(q[0]), "q25": float(q[1]), "q75": float(q[3]), "q95": float(q[4])}


def summary(d):
    """``d``: lens by annulus."""
    step = np.diff(d, axis=1)
    turn = (step[:, 1:] * step[:, :-1] < 0) & (np.minimum(abs(step[:, 1:]), abs(step[:, :-1])) > 0.1)
    return {"all_annuli": describe(d), "difference_from_host": describe(d - 1),
            "absolute_difference_from_host": describe(abs(d - 1)),
            "negative_or_zero": int((d <= 0).sum()), "at_floor": int((d < FLOOR + 0.005).sum()),
            "lenses_at_floor": int((d < FLOOR + 0.005).any(1).sum()),
            "below_half_of_host": int((d < 0.5).sum()), "above_1.5_times_host": int((d > 1.5).sum()),
            "jump_between_neighbours": describe(abs(step)),
            "reversals_per_lens": describe(turn.sum(1)),  # up then down, or the reverse, both by over 0.1
            "lens_min": describe(d.min(1)), "lens_max": describe(d.max(1)), "lens_sd": describe(d.std(1, ddof=1))}


def image_differences(folder):
    """Pixel S/N between noiseless images, as in controls2.py, for renders that hold them."""
    names, out = json.loads((folder / "render.json").read_text())["images"], {}
    for a, b in (("real", "matched"), ("real", "smear"), ("real", "twin"), ("smear", "matched")):
        snr = []
        for f in sorted(folder.glob("groups_*.npz")):
            with np.load(f) as z:
                x, y = (z["models"][:, names.index(k)].astype(float) for k in (a, b))
                var = 2 * np.maximum(np.maximum(x, y), 0) / z["exposure"][:, None, None] + BACKGROUND**2
                snr += list(np.sqrt(((x - y) ** 2 / var).sum((1, 2))))
        out[f"{a}_minus_{b}"] = describe(snr)
    return out


def main():
    source, target, figure = map(Path, sys.argv[1:4])
    rows = fits(source)
    tables = {"control": np.array([density(r, "mass") for r in rows]),
              "vortex": np.array([density(r, "own_mass") for r in rows])}
    c = tables["control"]
    out = {"source": source.name, "n_lenses": len(rows), "unit": "host surface density at the same radius",
           **{k: summary(d) for k, d in tables.items()},
           "control_by_annulus": [{"from": float(a), "to": float(b), "lenses_above_host": int((x > 1).sum())} | describe(x)
                                  for a, b, x in zip(FINE[:-1], FINE[1:], c.T)]}
    if source.is_dir():
        out["image_difference_snr"] = image_differences(source)
    target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#191919", "#666666", "#e1e0d9"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": grid})
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for x in c:
        ax.stairs(x, FINE, baseline=None, color="#257de0", alpha=0.25, lw=1)
    ax.stairs(np.median(c, 0), FINE, baseline=None, color="#257de0", lw=2.2, label="Fitted control (thick: median; thin: each lens)")
    ax.stairs(np.median(tables["vortex"], 0), FINE, baseline=None, color="#f47230", lw=2.2, label="Vortex, averaged around circles (median)")
    ax.axhline(1, color=muted, lw=1)
    ax.annotate("host alone", (3.0, 1), (2.98, 0.93), ha="right", va="top", fontsize=8, color=muted)
    ax.set(xlim=(0, 3), ylim=(0, 1.2 * c.max()), xlabel="Radius (arcsec)", ylabel="Surface density / host's")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(color=grid, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figure, dpi=180)
    print(json.dumps({**out["control"], **out.get("image_difference_snr", {})}, indent=1))


if __name__ == "__main__":
    main()
