"""Coverage of the combined interval, and power of the decision rules (no images, no networks).

Variance components are those of real minus smeared, axion log-odds, for the five networks of
Phase 4 (778 lenses). ``scale`` multiplies effect and spread together: a network whose logits are
twice as large. Networks of other architectures may vary more; ``network_sd`` explores that.

    python simulate_design.py ../results/design_simulation.json                 (four arms, first draft)
    python simulate_design.py ../results/design_simulation_two_arms.json 2      (the protocol's two arms)
"""

import json
import sys

import numpy as np
from crossed import summarise

VAR = {"network": 0.0004419, "lens": 0.0143338, "cell": 0.0259585}
MEAN = -0.0417


def run(rng, n, mean, scale=1.0, network_sd=None, reps=2000, margin=0.1, family=4):
    sd = VAR["network"] ** 0.5 if network_sd is None else network_sd
    cover = equal = differs = 0
    for _ in range(reps):
        d = scale * (mean + sd * rng.standard_normal((5, 1))
                     + VAR["lens"] ** 0.5 * rng.standard_normal((1, n))
                     + VAR["cell"] ** 0.5 * rng.standard_normal((5, n)))
        r = summarise(d, margin)
        cover += r["ci95"][0] <= scale * mean <= r["ci95"][1]
        # Worst case of Holm. The saved figures use the first draft's four arms; the protocol has two.
        equal += r["p_within_margin"] < 0.05 / family
        differs += r["p_differs"] < 0.05 / family and abs(r["mean"]) >= margin
    return {"n_lenses": n, "true_mean": round(scale * mean, 4), "scale": scale,
            "network_sd": round(scale * sd, 4), "coverage95": cover / reps,
            "p_no_meaningful_effect": equal / reps, "p_effect": differs / reps}


def main():
    rng = np.random.default_rng(20261227)
    family = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    out = {"variance_source": "Phase 4 raw_logits.npz, orig - smear, L >= 0.5, 778 lenses",
           "replicates": 2000, "rows": []}
    for n in (200, 400, 800):
        out["rows"] += [run(rng, n, MEAN), run(rng, n, 0.0)]
    for scale in (1.5, 2.0, 3.0):
        out["rows"].append(run(rng, 400, MEAN, scale))
    for sd in (0.05, 0.1):
        out["rows"].append(run(rng, 400, 0.0, network_sd=sd))
    for mean in (-0.15, -0.2, -0.3):
        out["rows"].append(run(rng, 400, mean))
    if family != 4:  # the protocol's design: 460 lenses, at the CNN, ResNet and C4 logit scales
        out |= {"family": family, "rows": [run(rng, 460, m, s, family=family)
                                           for s in (1.0, 1.72, 2.24) for m in (MEAN, 0.0)]}
    with open(sys.argv[1], "w", newline="\n") as fh:
        fh.write(json.dumps(out, indent=1) + "\n")
    for r in out["rows"]:
        print(r)


if __name__ == "__main__":
    main()
