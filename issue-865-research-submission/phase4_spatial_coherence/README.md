# Phase 4: do the CNNs use the arrangement of the axion vortex?

Follow-up to Phase 3 of [#865](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865). Five trained
`cnn_medium_s4` checkpoints from #360 were scored on 2,000 new simulated lenses on 25 December 2026.

**Why.** Phase 3 found that a vortex smeared into circles gives the same angular response as a real one. But the CNNs
rarely called those lenses axion, and smearing removes the line and its points together. Phase 4 uses the standard lenses, where
the CNNs do call axion, and keeps the points.

**What was held constant.** Every mass and its radius, the host, source, shear, exposure and noise random numbers.
**What was changed.** Only the angles of the masses. In the main test, each opposite pair of masses turns to its own random angle.

**Result.** On the 778 lenses with a vortex half-length of at least 0.5″, the axion log-odds change by **+0.027**
([0.017, 0.037] over lenses, [0.004, 0.050] over training seeds). Recognising the line would lower them. The frozen verdict is
"small effect", below the preset limit of 0.1, and the frozen answer is **no**: breaking up the arrangement does not
change predictions meaningfully. Because the effect is also not robust, a second row of the protocol's table would say
"inconclusive"; the size is below 0.1 either way, and only the sign is open
([explanation](REPORT.md#which-row-of-the-answer-table-applies)). Replacing the vortex with a smooth lens of the same
Einstein radius changes them by −0.689.

![Main result](figures/primary_result.png)

**What this does not show**

- The preset robustness requirement was **not met**: four of six comparisons agreed.
- It is an average. Single lenses typically change by about 0.12 logits.
- The smooth lens also has a heavier host and a different radial light profile, so −0.689 is not a pure substructure effect.
- It covers one architecture, one training set and simulated lenses. It does not show that CNNs cannot detect dark-matter
  substructure.

## Files

| Path | Contents |
|---|---|
| [`REPORT.md`](REPORT.md) | Method, all results, checks and limits |
| [`PROTOCOL.md`](PROTOCOL.md), `protocol.sha256` | Rules and script hashes, committed in `1643f41` before scoring. Local commit, so the time is self-attested |
| [`results/summary.json`](results/summary.json) | All planned statistics and the frozen decision |
| `results/raw_logits.npz`, `groups.csv` | Every logit of the main run; the parameters of every lens |
| `results/per_lens.csv`, `per_seed.csv` | Changes per lens and per training seed |
| `results/post_hoc.json` | Checks chosen **after** seeing the results; no decision uses them |
| `results/*check.json`, `pilot_physics.json`, `verification.json`, `logs/` | Output of the checks, and the freeze, scoring and analysis logs |
| `scripts/`, `tests/`, `figures/` | Code, tests and figures |

The scripts import modules from `../scripts/phase1`, so keep this folder where it is. The parent folder is the Phase 1–3
package. Its `README.md` and `SHA256SUMS` do not cover this folder.

Not included because of size: the renders (about 7 GB), the supersampled logits, the pooled features and the radial light
profiles. The 3× rendering check, the out-of-distribution check and the held-out R² therefore need step 2 below.

## Reproduce

**1. Check the stored results.** No GPU, checkpoint or simulator is needed. From this folder, after `uv sync`:

```bash
sha256sum -c protocol.sha256
uv run pytest tests/test_phase4.py
uv run python scripts/verify.py results      # main numbers with separate code; rewrites verification.json
uv run python scripts/post_hoc.py results    # rewrites post_hoc.json
```

**2. Repeat the experiment.** Rendering needs the simulator environment, and scoring needs an NVIDIA GPU. Package versions,
checkpoint source and checkpoint hashes are the same as in Phase 3: see
[`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md#2-environment). `WORK` is a folder outside the
repository (about 7 GB), and `CKPT` holds the five `.pt` files and `radial_baseline.npz`.

```bash
# Simulator environment
python scripts/render.py $WORK/main --namespace 866 --groups 2000
python scripts/render.py $WORK/ss3 --namespace 866 --groups 300 --supersampling 3
python scripts/check_physics.py $WORK/main $WORK/physics_check.json

# GPU environment (finished files are skipped, so an interrupted run can be resumed)
python scripts/score.py --renders $WORK/main --checkpoints $CKPT --out $WORK/main_scores
python scripts/score.py --renders $WORK/ss3 --checkpoints $CKPT --out $WORK/ss3_scores

# Project environment
python scripts/analyse.py --renders $WORK/main --scores $WORK/main_scores \
    --renders-ss3 $WORK/ss3 --scores-ss3 $WORK/ss3_scores --out $WORK/results
python scripts/plot.py --renders $WORK/main --results $WORK/results --figures $WORK/figures
```
