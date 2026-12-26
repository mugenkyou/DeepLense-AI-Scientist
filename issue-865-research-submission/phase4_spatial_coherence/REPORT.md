# Phase 4: do the CNNs use the arrangement of the axion vortex?

Follow-up to [#865](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865). Experiment run on 25 December 2026.
The rules were fixed beforehand in [`PROTOCOL.md`](PROTOCOL.md).

## Summary

**No, not on average.** The axion vortex in these simulations is a straight line of 100 equal
masses. We broke that line up while keeping every mass and every radius the same. The CNNs' axion
score changed by **+0.027 logits**. Recognising the line would have made it fall, and the change is
well below the 0.1 logits we set in advance as the smallest effect that matters.

Replacing the vortex with a smooth lens of the same Einstein radius changes the score by
**−0.689 logits**. So the CNNs respond to that replacement, but hardly to how the vortex is arranged.
A vortex smeared into circles gives almost the same response as the real one (+0.731 against +0.689; this
split was made after seeing the results). Part of that response may come from the heavier host of the smooth
lens (see Limits).

The pre-set robustness check **was not met**: two of its six comparisons did not clearly agree. Two rows
of the protocol's answer table then apply, one giving "no" and one "inconclusive". We report "no", because
both intervals lie inside ±0.1. Only the sign of the change is open (see
[Which row of the answer table applies](#which-row-of-the-answer-table-applies)).

This is a statement about the average. Single lenses do move, typically by about 0.12 logits, but
they move just as much per unit of image change when the intact line is only turned to a new
direction.

## Question

Phase 3 found that a real vortex and one smeared into circles got about the same angular response.
That test used lenses where the CNNs call only about 2% of axion images axion, so there may have
been little response left to lose. Phase 4 asks the question again on the standard lenses, and
breaks up the arrangement in several ways.

- **Hypothesis:** the CNNs recognise the line, so breaking it up lowers the axion score.
- **Null:** breaking it up gives no systematic change of 0.1 logits or more.

## Method

**Lenses.** 2,000 new simulated lenses, none failed. No simulation seed is shared with earlier
phases or with training. The main analysis uses the **778 lenses whose vortex half-length L is at
least 0.5″**. For shorter vortices, rearranging barely changes the image. The cut was set from
pilot images, before any trained CNN was scored.

**Versions of each lens.** Host, source, shear, exposure and noise random numbers are shared. Only
the angles of the masses change, so the mass inside every radius is the same.

| Version | What happens to the line |
|---|---|
| Rearranged (**main test**) | Each opposite pair of masses turns to its own random angle; 4 versions averaged |
| Dispersed | Pairs are spread evenly in angle |
| Independent | Every mass gets its own random angle; the centre of mass moves |
| Wedge 30°, 60° | Pairs stay within 30° or 60° of the line |
| Smeared | Mass is spread evenly around each circle |
| Quadrupole only | Smeared, plus the line's lowest-order angular term |
| Turned (**control**) | The line stays intact and points in a new direction; 4 versions averaged |
| Smooth twin (**scale**) | No substructure; a heavier host gives the same Einstein radius |

![One lens in each version, and its difference from the smooth twin](figures/construction.png)

**Networks.** The five trained `cnn_medium_s4` checkpoints from #360, plus the radial ridge baseline.

**Score.** Axion log-odds, which is the logit of the predicted axion probability, averaged over two
noise draws.

**Uncertainty.** Two 95% intervals, kept separate: one over lenses (bootstrap), one over the five
training seeds (Student-t). A combined interval is given for the main test.

**Decision rule, fixed before scoring.** An *effect* needs both intervals on the same side of 0 and
a mean of at least 0.1. If the mean is smaller, it is a *small effect*. If both intervals lie inside
±0.1 but at least one includes 0, it is *no meaningful effect*.

## Results

### Main result

Change in axion log-odds from the original lens, 778 lenses:

| Version | Mean | 95% over lenses | 95% over seeds | Verdict |
|---|---:|---|---|---|
| **Rearranged (main test)** | **+0.027** | [0.017, 0.037] | [0.004, 0.050] | small effect |
| Dispersed | +0.033 | [0.023, 0.043] | [0.007, 0.058] | small effect |
| Independent | +0.022 | [0.012, 0.033] | [−0.001, 0.045] | no meaningful effect |
| Wedge 30° | +0.018 | [0.013, 0.023] | [0.002, 0.034] | small effect |
| Wedge 60° | +0.025 | [0.017, 0.032] | [0.000, 0.049] | small effect |
| Smeared | +0.042 | [0.032, 0.052] | [0.015, 0.069] | small effect |
| Quadrupole only | +0.027 | [0.023, 0.032] | [0.008, 0.047] | small effect |
| Turned (control) | +0.009 | [−0.002, 0.021] | [−0.004, 0.023] | no meaningful effect |
| Smooth twin (scale) | −0.689 | [−0.739, −0.638] | [−0.850, −0.529] | effect |

![Main result](figures/primary_result.png)

- All five CNNs give a small positive change in the main test: 0.028, 0.033, 0.006, 0.054, 0.013.
- The planned combined interval, [−0.000, 0.054], just includes 0. The method used on the Phase 3 page (crossed random
  effects, applied here after seeing the results to the `rearranged_seed*` columns of `results/per_lens.csv`) gives
  [0.004, 0.049]. So whether the sign is established depends on the method. Both intervals lie inside ±0.1.
- The frozen rule for a small effect gives the answer **"no: disrupting the arrangement does not
  change predictions meaningfully"**.

![Change by remaining alignment and by vortex length](figures/by_configuration.png)

### Robustness check: not met

The protocol called the main result robust only if all six of these agreed with it. Four did.

| Comparison | Requirement | Met? |
|---|---|---|
| Dispersed | Both intervals exclude 0, same sign | Yes |
| Smeared | Both intervals exclude 0, same sign | Yes |
| Raw axion logit | Both intervals exclude 0, same sign | Yes |
| 3× supersampled renders | Same sign | Yes |
| Independent | Both intervals exclude 0, same sign | **No**, the seed interval reaches −0.001 |
| Noiseless images | Both intervals exclude 0, same sign | **No**, +0.006, both intervals include 0 |

So the small positive change should not be treated as an established effect.

#### Which row of the answer table applies

*Added on 27 December 2026, after [maintainer review](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865#issuecomment-8101599264).
No number, verdict or frozen file was changed.*

A small effect that is not robust fits two rows of the answer table in [`PROTOCOL.md`](PROTOCOL.md):

| Row | Answer |
|---|---|
| No meaningful effect, or small effect | no |
| Inconclusive, or not robust | inconclusive |

The protocol does not say which row comes first. This report uses the first, for two reasons:

- The analysis code frozen with the protocol (`decide` in [`scripts/analyse.py`](scripts/analyse.py)) checks that row
  first, so "no" is the answer it returned. The order was set before scoring (the time is self-attested, see Limits).
- The question was whether the change reaches 0.1 logits. Both intervals, [0.017, 0.037] over lenses and
  [0.004, 0.050] over seeds, lie inside ±0.1, so the size is settled under either row.

What remains uncertain is the **sign** of the change, not whether it reaches the preset limit. A reader who prefers the
second row should take "inconclusive" to mean only that.

### Other scores for the main test

| Score | Mean change | 95% over lenses | 95% over seeds |
|---|---:|---|---|
| Raw axion logit | +0.018 | [0.010, 0.026] | [0.008, 0.029] |
| Axion minus no-substructure | +0.033 | [0.016, 0.050] | [0.019, 0.048] |
| Axion minus CDM | +0.023 | [0.014, 0.032] | [0.004, 0.042] |
| Axion probability | +0.004 | [0.002, 0.006] | [0.001, 0.007] |

### Radial ridge baseline

The ridge model sees only the radial light profile. Rearranging changes its axion log-odds by −0.007
([−0.016, 0.002] over lenses), and the smooth twin by −0.205 ([−0.222, −0.187]).

### Predicted classes

- The CNNs call 59.2% of the original images axion, and 59.7% to 59.8% after rearranging.
- Rearranging changes about 4% of individual predictions. Turning the intact line changes about 5.5%.
- The axion score barely separates the original from a rearranged version: AUC 0.495, where 0.5 is
  chance. Compared lens by lens, the original scores higher 43% of the time.

### Single lenses

An average near zero could hide large changes that cancel, so we also measured the typical size of
the change regardless of sign. This estimate is built so that noise does not inflate it.

| Version | Typical change, logits | 95% over lenses | Image change (S/N) | Change per unit S/N |
|---|---:|---|---:|---:|
| Rearranged | 0.123 | [0.115, 0.131] | 13.8 | 0.0089 |
| Turned, line intact | 0.165 | [0.156, 0.174] | 18.9 | 0.0087 |
| Smooth twin | 0.982 | [0.935, 1.024] | 14.8 | 0.0665 |

Per unit of image change, breaking the line and turning it have the same effect: ratio **1.02**
[0.97, 1.07]. This suggests the CNNs react to where the disturbance falls on the ring, not to
whether it forms a line.

### Making CDM more line-like

The vortex is already perfectly aligned, so a "more coherent" version had to be built from CDM
instead, by putting its subhaloes on one line. That does not raise the axion score: −0.039, with
intervals [−0.091, 0.015] over lenses and [−0.085, 0.007] over seeds.

![CDM alignment](figures/cdm_alignment.png)

As a pipeline check, giving the CDM subhaloes new random angles should change nothing on average. The
change is −0.009, with [−0.057, 0.037] over lenses. The interval over seeds, [−0.016, −0.001],
narrowly excludes 0. It treats these particular lenses as fixed, so it does not cover their chance
differences.

### Lenses from Phase 3's design

With the lighter, ring-matched host, rearranging gives +0.033 ([0.014, 0.052] over lenses,
[−0.007, 0.073] over seeds). By the same rule this is no meaningful effect, in line with Phase 3.

![Change per lens](figures/per_lens.png)

## Exploratory results

These were chosen after seeing the results, unless stated otherwise. No decision uses them.

### The whole vortex against its smeared version (post hoc)

Change in axion log-odds from the smooth twin, 778 lenses (`results/post_hoc.json`):

| Lens | Mean | 95% over lenses | 95% over seeds |
|---|---:|---|---|
| Real vortex | +0.689 | [0.638, 0.739] | [0.529, 0.850] |
| Smeared into circles | +0.731 | [0.681, 0.777] | [0.559, 0.904] |

A vortex with no angular structure gives the full average response. This does not say what the CNNs respond to: against
the twin, the host mass and the radial light profile change as well.

### The direction of the vortex

The average hides a pattern with the angle between the original vortex and the shear axis:

| Original angle from shear axis | Lenses | Version | Mean | 95% over lenses | 95% over seeds |
|---|---:|---|---:|---|---|
| 0–30° | 265 | Rearranged | +0.093 | [0.081, 0.105] | [0.069, 0.117] |
| | | Turned, line intact | +0.085 | [0.070, 0.101] | [0.054, 0.117] |
| 30–60° | 265 | Rearranged | +0.039 | [0.023, 0.055] | [−0.044, 0.123] |
| | | Turned, line intact | +0.017 | [−0.002, 0.034] | [−0.052, 0.085] |
| 60–90° | 248 | Rearranged | −0.057 | [−0.075, −0.039] | [−0.113, −0.002] |
| | | Turned, line intact | −0.080 | [−0.099, −0.060] | [−0.138, −0.022] |

Vortices near the shear axis seem to score lower than those across it. Moving the masses away from
either position then shifts the score back towards the average, which grouping by the original angle builds in. The
intact line shows a similar pattern, so this looks like an effect of **direction**, not of being a line. The shear, the
host's long axis and the pixel grid share one axis in every lens, so these data cannot say which of them matters.

The split of the main test by angle was planned as a secondary result. The comparison with the
turned line was **added after seeing the results**, so it needs its own test on new lenses.

## Checks

| Check | Result |
|---|---|
| Finer rendering (3× supersampled, 117 lenses) | Same sign: +0.023, against +0.020 for the same lenses at standard resolution |
| Renders against stock lenstronomy (6 lenses) | Largest difference below 1e-6 |
| Mass inside each radius | Unchanged in every rearranged version |
| Unusual inputs | Rearranged images look as ordinary to the CNNs as the originals (4.4–4.6% beyond the originals' 95th percentile; 5% expected) |
| New scorer against Phase 1 logits | Largest gap 0.0052 logits, mean 0.0012 |
| Main numbers recomputed with separate code | Agree to 1e-15 |
| Phase 4 tests (invariants, scoring, decision rules) | 58 passed |
| Protocol, rendering, scoring and analysis files | Match the hashes recorded before scoring |

**On the noiseless images.** They were part of the robustness check and did not meet it. We found
afterwards that the CNNs never call a noiseless image axion, so these images are probably too unlike
the training data to say much. That is an explanation made after seeing the results, not a reason to
drop the check.

## Limits

- **What the vortex effect means.** The smooth twin also has a heavier host. The CNNs still call it
  axion 40% of the time, against 0.4% for the simulator's own no-substructure images. The change in
  the radial light profile predicts 71% of the variation in the twin's score change (held-out R²).
  Much of what the CNNs use may therefore be mass and radial light, not substructure as such.
- **The 0.1 threshold.** It was chosen as about 8% of an expected vortex effect of 1.2 logits. On
  these longer vortices the effect is 0.689, so 0.1 is about 15% of it. The main result, 0.027, is
  about 4%.
- **What changes with the angles.** Multipoles, magnification and the light profile all follow from
  the angles and cannot be held fixed. The test covers arrangement at a fixed radial mass profile,
  not coherence alone.
- **Scope.** One architecture, five training seeds, simulated lenses, and vortices with L ≥ 0.5″.
  This does not show that no CNN could learn the arrangement.
- **Freeze time.** The protocol was committed locally before scoring, so its timestamp is
  self-attested.
- **Interruption.** Low memory stopped the background scoring and the queued supersampled render
  part-way through. Both were resumed and completed before the analysis was run.

## Conclusion

Across 778 paired lenses, breaking up the vortex at fixed masses and radii did not lower the CNNs'
axion score. This agrees with Phase 3, and does so on lenses where the CNNs do predict axion. For
these five networks, there is no evidence that the line-like arrangement is what drives the axion
prediction.

## Possible future work

The question is answered for these five networks, and more versions of the same test are not planned. The
[maintainer review](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865#issuecomment-8101599264)
suggested separate questions for later. None of them is needed to complete #865.

1. **Other architectures.** Compare the real with the smeared vortex as the one primary contrast. No training is needed
   where suitable checkpoints exist.
2. **What the −0.689 is made of.** Use a smooth twin that matches the radial light profile as closely as the Einstein
   radius. This would test whether the CNNs respond to substructure or mostly to mass and radial light.
3. **The direction pattern.** If the exploratory result above is tested, give the shear a random angle, so that it no
   longer shares an axis with the pixel grid.

Any new run needs new lenses, and its protocol posted on the issue before scoring.
