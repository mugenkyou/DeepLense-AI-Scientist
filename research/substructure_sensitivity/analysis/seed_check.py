"""Check that the study's lens seeds are new. Needs only the generator's seeding rule.

    python seed_check.py <out.json> <training seeds>

Fails on any shared seed.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import gen_model1_distribution_shift as gen  # noqa: E402

NAMESPACE, GROUPS = 867, 1200
#: Every earlier use of the rule: #360 (1, 2), #865 (3, 865, 866, 8660), pilots of the two drafts (8670; 8680, 8681).
EARLIER = {1: 100, 2: 100, 3: 100, 865: 1000, 866: 2000, 8660: 160, 8670: 60, 8680: 48, 8681: 48}
STREAMS = ("lens", "source", "observation", "redraw")


def drawn(namespace, groups):
    return {gen.seeds(g, namespace)[k] for g in range(groups) for k in STREAMS}


new = drawn(NAMESPACE, GROUPS)
shared = {f"[360, {n}]": len(new & drawn(n, k)) for n, k in EARLIER.items()}
holdout = {int(s) for g in range(100) for s in np.random.SeedSequence([731, 1, g]).generate_state(4)}
shared["[731, 1]"] = len(new & holdout)
training = {int(s) for s in sys.argv[2:]}
shared["training streams"] = len(new & training)
out = {"namespace": [360, NAMESPACE], "groups": GROUPS, "distinct_seeds": len(new),
       "expected_seeds": 4 * GROUPS, "training_seeds": sorted(training), "shared_with": shared}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n", newline="\n")
print(json.dumps(out))
if len(new) != 4 * GROUPS or any(shared.values()):
    raise SystemExit("FAILED: the seeds are not all new")
