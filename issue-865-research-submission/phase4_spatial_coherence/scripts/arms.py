"""Geometry of the Phase 4 interventions (NumPy only).

A substructure population is ``(t, z)``: ``t = theta_E**2`` of each point mass, which is
proportional to its mass, and ``z = x + iy`` in arcsec from the lens centre. Every arm keeps
``t`` and ``|z|`` of every point and changes only its polar angle, so the mass inside every
radius, and with it the circularly averaged deflection, cannot change.

The axion vortex is 100 equal masses at ``linspace(-L, L)`` on one line through the centre,
so point ``i`` and point ``-1-i`` form a pair at ``+r`` and ``-r``.
"""

import numpy as np

K = 4  # realisations of the random arms
GOLDEN = (np.sqrt(5) - 1) / 2
#: Point arms of the vortex, then the two arms that have no point masses (see ``multipoles``).
VORTEX = ("orig", *(f"rearr{k}" for k in range(K)), *(f"rot{k}" for k in range(K)),
          "disp", "iid", "wedge30", "wedge60")
FIELDS = {"smear": (0,), "quad": (0, 2)}
CDM = ("cdm_orig", "cdm_rearr", "cdm_line")
RING_MATCHED = ("orig", *(f"rearr{k}" for k in range(K)), "disp", "smear")
IMAGES = ("no_sub", "twin", *VORTEX, *FIELDS, *CDM, *(f"rm_{a}" for a in RING_MATCHED))


def vortex_arms(z, rng):
    """``{arm: positions}`` for a vortex ``z`` ordered along its line."""
    n = len(z)
    half = n // 2
    r = np.abs(z)
    if n % 2 or not np.allclose(z, -z[::-1], atol=1e-12):
        raise ValueError("expected a line of antipodal pairs")
    phi = np.angle(z[-1])
    side = np.where(np.arange(n) < half, np.pi, 0.0)

    def pairs(angle):
        """Both points of a pair turn together, so the centre of mass stays put."""
        angle = np.broadcast_to(angle, half)  # innermost pair first
        return r * np.exp(1j * (np.append(angle[::-1], angle) + side))

    out = {"orig": z}
    out |= {f"rearr{k}": pairs(rng.uniform(0, np.pi, half)) for k in range(K)}
    out |= {f"rot{k}": pairs(rng.uniform(0, np.pi)) for k in range(K)}
    out["disp"] = pairs(phi + np.pi * (GOLDEN * np.arange(half) % 1))
    out["iid"] = r * np.exp(1j * rng.uniform(0, 2 * np.pi, n))
    for w in (30, 60):
        out[f"wedge{w}"] = pairs(phi + np.radians(rng.uniform(-w, w, half)))
    return out


def cdm_arms(z, rng):
    """The simulator's CDM population, new angles, and the same subhaloes on one line."""
    r, n = np.abs(z), len(z)
    line = rng.uniform(0, np.pi) + np.pi * rng.integers(0, 2, n)
    return {"cdm_orig": z, "cdm_rearr": r * np.exp(1j * rng.uniform(0, 2 * np.pi, n)),
            "cdm_line": r * np.exp(1j * line)}


def deflect(t, z, at):
    """Complex deflection of point masses at the positions ``at``."""
    out = np.zeros(np.shape(at), complex)
    for i in range(0, len(z), 25):
        d = np.asarray(at)[..., None] - z[i:i + 25]
        out += (t[i:i + 25] * d / (d.real**2 + d.imag**2)).sum(-1)
    return out


def multipoles(t, z, at, orders):
    """The same deflection with only some angular orders of the mass distribution.

    Order 0 alone smears every point around its circle (Phase 3's control). Orders 0 and 2
    add the quadrupole, the lowest order a line of pairs has.
    """
    order = np.argsort(np.abs(z))
    t, z = t[order], z[order]
    k = np.searchsorted(np.abs(z), np.abs(at))
    conj = np.zeros(np.shape(at), complex)
    for m in orders:
        inner = np.append(0, np.cumsum(t * z**m))
        conj += inner[k] / at ** (m + 1)
        if m:
            outer = np.append(0, np.cumsum((t / z**m)[::-1]))[::-1]
            conj -= at ** (m - 1) * outer[k]
    return conj.conj()


def geometry(t, z):
    """Angular moments. ``order2`` is 1 for a line and near 0 for a dispersed population."""
    def moment(m, p=0):
        w = t * np.abs(z) ** p
        return float(np.abs((w * np.exp(1j * m * np.angle(z))).sum()) / w.sum())
    return {"centroid": float(np.abs((t * z).sum()) / t.sum()),
            "order1": moment(1), "order2": moment(2), "order4": moment(4),
            "quadrupole": moment(2, 2)}


def invariant_errors(t, z0, z):
    """Largest change in any radius, and in the mass inside any radius (as a fraction)."""
    r0, r = np.abs(z0), np.abs(z)
    edges = np.sort(r0)
    edges = np.append((edges[1:] + edges[:-1]) / 2, edges[-1] * 1.01)
    edges = edges[np.min(np.abs(edges[:, None] - r0), 1) > 1e-9]  # antipodal radii coincide
    inside = [np.array([t[q < e].sum() for e in edges]) for q in (r0, r)]
    return {"radius": float(np.abs(r - r0).max()),
            "enclosed": float(np.abs(inside[0] - inside[1]).max() / t.sum())}
