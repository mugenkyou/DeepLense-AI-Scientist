# Cross-architecture test of the vortex arrangement: readiness report

27 December 2026 · branch `research/cross-architecture-vortex` from `main` at `2faba7a`

**The question is not answered yet. Everything up to scoring is built and checked; scoring waits for the protocol to be
posted on #865 and agreed.** The maintainer asked for that order, and for new measured studies to wait for #494, #425
and #731, all still open on this date. No trained network has been run on a real-versus-smeared pair in this work.

| Stage | State |
|---|---|
| 1. Literature and repository | complete |
| 2. Experimental design | complete, needs maintainer review |
| 3. Implementation | complete |
| 4. Validation | complete |
| 5. Measurements | **not started** |
| 6. Independent reproduction | not applicable yet |
| 7. Research review | design reviewed, see [`INTERNAL_CRITICAL_REVIEW.md`](INTERNAL_CRITICAL_REVIEW.md) |

## What was known

- Phase 4 (five `cnn_medium_s4`, 778 lenses): real minus smeared vortex −0.042 logits, real minus smooth twin +0.689.
- The maintainer considers the question answered for those five networks and suggested this contrast for other architectures.
- #731 trained ResNet, C4 and hybrid networks on the same 1,800 images, and released them. #945 reports their accuracy
  under distribution shift. Neither says anything about arrangement.

## Can it be done without training? Yes

| Check | Result | Data |
|---|---|---|
| Checkpoints | 35 of 35 files match the SHA-256 values published in #945 | `analysis/checkpoints.json` |
| Loading and preprocessing | All 35 nominal confusion matrices of #945 reproduced exactly, 300 images each | `results/loader_validation_gpu.json` |
| CPU against GPU, TF32 off | Largest logit gap 1.6e-5 (30 images per network) | `results/precision.json` |
| Renderer against Phase 4 | 20 lenses, 4 images each: no pixel differs, noiseless or noisy | `results/render_parity.json` |
| New lens seeds | 4,800 seeds, none used before | `results/seed_check.json` |
| Statistics against Phase 4 | −0.042 and +0.689 recovered from the published logits | `results/phase4_reanalysis.json` |
| Full dry run, untrained weights | Runs end to end; every arm with a verdict is "not assessable" and the answer is "open", as they should be | `results/dry_run_untrained_two_arms.json` (first draft: `dry_run_untrained.json`) |

All architectures take the same raw counts, normalised with the mean and standard deviation stored in each checkpoint, and
return the same three classes. The comparison is fair in that sense. It is **not** fair to compare raw logit differences
between architectures, for the reason below.

## What the design work found

![Logit scale and its effect on a fixed limit](figures/design.png)

*Left: axion minus no-substructure gap in axion log-odds on 100 + 100 standard images, per network (small) and mean of five
(large). Right: simulation with Phase 4's variances, 460 lenses, 600 repeats per point, corrected for the first draft's four arms. Data:
`results/blind_scale.json`, `results/figure_power_curve.csv`; script: `analysis/plot_design.py`.*

1. **A fixed limit of 0.1 logits does not transfer.** Logits of the 60-epoch ResNet and C4 networks are 1.7 and 2.2 times as
   spread as those of the Phase 4 networks. If they behaved exactly alike, relative to their own scale, the fixed limit
   would call it "no meaningful effect" in about 26% and 4% of studies (18% and 2% with the first draft's four-arm correction, as in the figure). The protocol therefore adds a limit relative to each
   network's own vortex response.
2. **More lenses would not help much.** Going from 400 to 800 lenses moves the chance of the right conclusion from 95.0% to
   95.9% (four-arm correction). The five training seeds set the limit.
3. **The hybrid cannot speak for its architecture.** All five runs stalled up to epoch 15 and ended at 56 to 67% training accuracy, against 90% or more for the other 60-epoch
   arms of the main comparison (`results/training_status.csv`). Its class gap is 0.3 times the reference, and two of its five networks have almost none. It may even pass the gate; that would
   show that these files react to the vortex, not that they represent a trained hybrid.

## Roles of the arms

| Role | Arms | Correction | Can change the answer? |
|---|---|---|---|
| Confirmatory | ResNet, C4 | Holm over the two, for each test | yes, it is decided by them |
| Reference | CNN, 60 epochs and Phase 3/4 networks | none | only by holding back "generalises" |
| Exploratory | hybrid | none | no |
| Descriptive | CNN 25 epochs (T4), small C4 | none, no verdict | no |

The first draft had the CNN and the hybrid in the Holm family. Both were moved before any scoring. This makes the correction for ResNet and C4 less strict (a factor of 2 instead of 4 for the
smaller p-value), which the maintainer should know when judging it. No limit was changed.

These use standard images only, so they reveal nothing about the contrast under test.

One correction to earlier numbers: with one interval over seeds and lenses, Phase 4's real minus smeared difference is
[−0.068, −0.015]. It is small, 6% of the vortex response, but it is not zero.

## Limits

- Five training seeds per arm, one training set, one simulator.
- Smearing removes the line *and* the graininess. A result would not say which one matters.
- The simulation takes its variances from the CNN. If other architectures vary more between seeds, power is lower: with a
  between-network SD of 0.1 logits, a true zero is recognised only 9% of the time (`results/design_simulation.json`).
- The scale estimate uses the axion and no-substructure classes, not the vortex response itself.

## Next step

Post [`ISSUE_COMMENT_DRAFT.md`](ISSUE_COMMENT_DRAFT.md) with the protocol, agree on the relative limit, then run the two commands in
[`REPRODUCE.md`](REPRODUCE.md), section 4.

## Sources

- S. Alexander, S. Gleyzer, E. McDonough, M. W. Toomey, E. Usai, *Deep Learning the Morphology of Dark Matter Substructure*,
  ApJ 893, 15 (2020), [arXiv:1909.07346](https://arxiv.org/abs/1909.07346). The classification task.
- D. J. Schuirmann, J. Pharmacokinet. Biopharm. 15, 657 (1987), [doi:10.1007/BF01068419](https://doi.org/10.1007/BF01068419).
  Two one-sided tests.
- D. Lakens, *Equivalence Tests: A Practical Primer*, Soc. Psychol. Personal. Sci. (2017),
  [PMC5502906](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906). Choosing limits from the smallest effect of interest.
- [#865](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865), [#731](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/731),
  [#945](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/945) (open pull request, so its numbers may still change).

Papers were checked at abstract or catalogue level, not read in full.
