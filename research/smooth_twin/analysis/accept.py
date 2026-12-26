"""Apply the acceptance criteria of ``CONTROL_DESIGN.md`` to the pilot.

    python accept.py ../results/pilot_controls.json ../results/acceptance.json
"""

import json
import sys

import numpy as np

pilot = json.loads(open(sys.argv[1]).read())["lenses"]
ok = [r for r in pilot if not r["error"]]
long = [r for r in ok if r["half_length"] >= 0.5]
out = {"n_pilot": len(pilot), "n_failed": len(pilot) - len(ok), "n_long": len(long), "controls": {}}
for name in ok[0]["controls"]:
    c = [r["controls"][name] for r in long]
    ring, pixel, light = (np.array([x[k] for x in c]) for k in ("ring_snr", "pixel_snr", "light_ratio"))
    limits = {"slope": lambda x: 1.5 <= x["slope"] <= 2.5,
              "annuli": lambda x: x["lowest_density"] > 0,
              "positive": lambda x: x["lowest_density"] > 0}.get(name, lambda x: True)
    checks = {"einstein_radius": max(x.get("radius_error", 0) for x in c) < 1e-3,
              "ring_snr": bool(np.median(ring) <= 1 and np.mean(ring <= 2) >= 0.9),
              "total_light": bool(np.mean(abs(light - 1) <= 0.01) >= 0.9),
              "signal_left": bool(np.median(pixel) >= 5),
              "physical": all(map(limits, c)), "failures": out["n_failed"] <= 0.05 * len(pilot)}
    out["controls"][name] = {
        "ring_snr_median": float(np.median(ring)), "ring_snr_p90": float(np.quantile(ring, 0.9)),
        "pixel_snr_median": float(np.median(pixel)),
        "light_error_p90": float(np.quantile(abs(light - 1), 0.9)),
        "checks": checks, "accepted": all(checks.values())}
    print(name, out["controls"][name])
open(sys.argv[2], "w", newline="\n").write(json.dumps(out, indent=1) + "\n")
