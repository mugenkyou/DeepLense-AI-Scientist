# What is the smooth-twin difference made of?

27 December 2026 · branch `research/smooth-twin-control` from `main` at `2faba7a`

## Summary

1. **From data already published (exploratory):** the +0.689 logits between a real vortex and Phase 4's smooth twin follow the
   mismatch in the *radial mass profile*, not the presence of substructure. For vortices longer than 1.8″, where the two
   profiles agree, the five networks barely react: −0.033 [−0.070, 0.004]. The images still differ clearly there, with a
   median S/N of 16. For the shortest vortices, which act as one central point mass, the response is largest: +1.74.
2. **A better control now exists.** It matches the radial light to a median of 0.04 noise units, against 6.6 for the Phase 4 twin,
   with the same Einstein radius. It passed criteria written down before it was rendered. The first four candidates did not. **Its mass is
   uneven,** which shows in the images, so its result must be read beside the smeared vortex.
3. **It has not been scored.** The protocol waits for review on #865.

| Stage | State |
|---|---|
| 1. Literature and repository | complete |
| 2. Experimental design | complete, needs maintainer review |
| 3. Implementation | complete |
| 4. Validation | complete, on images and with untrained networks |
| 5. Measurements | re-analysis complete; new scoring **not started** |
| 6. Independent reproduction | not done |
| 7. Research review | [critical review](#critical-review) |

## Re-analysis of the Phase 4 logits

The twin's extra mass grows in proportion to radius everywhere. The vortex's does so only up to its half-length L. So an
equal Einstein radius gives an equal radial mass profile only when L reaches past the ring (about 1.3″).

![Response and image difference by vortex length](figures/response_by_length.png)

*Five networks, 2,000 lenses. Points: mean over networks and lenses. Bars: 95% interval over both. Data: `results/reanalysis.json`,
script: `analysis/reanalysis.py`, `analysis/plot.py`.*

| L (″) | Lenses | Real − twin | Smeared − twin | Image S/N, real vs twin |
|---|---:|---|---|---:|
| 0–0.1 | 517 | +1.743 [1.387, 2.099] | +1.743 [1.387, 2.099] | 9.5 |
| 0.1–0.25 | 420 | +1.724 [1.377, 2.071] | +1.725 [1.378, 2.072] | 9.4 |
| 0.25–0.5 | 285 | +1.708 [1.357, 2.059] | +1.714 [1.361, 2.066] | 9.6 |
| 0.5–0.8 | 205 | +1.576 [1.252, 1.901] | +1.588 [1.260, 1.916] | 9.9 |
| 0.8–1.2 | 173 | +1.046 [0.794, 1.297] | +1.093 [0.829, 1.357] | 12.4 |
| 1.2–1.8 | 175 | +0.227 [0.113, 0.341] | +0.292 [0.166, 0.417] | 16.5 |
| 1.8–3.1 | 225 | −0.033 [−0.070, 0.004] | +0.014 [0.006, 0.023] | 16.2 |

If the networks recognised clumps or a line, the longest vortices should give the strongest response, because they disturb the
arcs most. They give none. The ridge baseline, which *can only* see radial light, follows the same curve: +0.53, +0.51, +0.54, +0.47, +0.28,
+0.08 and +0.01 from the shortest to the longest bin (`ridge_mean` in the same file). This is the pattern expected from networks that read the radial profile. It also means that Phase 4's
+0.689 is an average over very different lenses, set by the L ≥ 0.5″ cut.

**What does not fit so simply.** The *size* of the radial-light difference does not explain the curve. Real against twin, it falls only from 3.6% to 2.3% from the
shortest to the longest bin (`relative_light_gap`), while the response falls to zero. Only the smeared vortex, whose mass profile really matches the twin's, ends at 0.2%. So the
direction of the light change must matter, not just its amount: for long vortices, both the networks and the ridge ignore the radial change that is left. The data link the response to the mismatch in the *mass
profile*; they do not show that radial light alone produces it.

The split was chosen after Phase 4's results were known. The protocol contains a test of it on new lenses.

## Building the control

![Radial-light mismatch of each control](figures/control_match.png)

*Pilot lenses with L ≥ 0.5″: 18 from namespace 8680, 14 from 8681. Ring S/N: root of summed squared ring-mean differences in noise
units. Data: `results/pilot_controls.json`, `results/pilot2_controls.json`.*

| Control | Median ring S/N (limit 1) | Lenses with total light within 1% (at least 90%) | Difference left, S/N (at least 5) | Accepted |
|---|---:|---:|---:|---|
| Phase 4 twin | 5.2 / 6.6 | 11 of 18 / 4 of 14 | 15.4 / 14.1 | no |
| Smeared vortex | 3.6 / 2.3 | 16 of 18 / 13 of 14 | 15.1 / 11.6 | no |
| Power-law host | 4.1 | 18 of 18 | 15.2 | no |
| 9 annuli | 2.5 | 18 of 18 | 14.6 | no |
| **18 positive annuli** | **0.04** | **14 of 14** | **13.4** | **yes** |

Two values are first and second pilot. **The first round failed.** A follow-up fit (`results/fit_limit.json`) showed that 9
annuli cannot do better, and that 18 can, but with negative mass. Revision 2 kept the criteria, required positive mass, and was
judged on new lenses. No network was used at any point.

### Weakness of this control: uneven mass

*Added after review, from the saved fits and pilot renders. The table above is unchanged.*

![Annular density of the fitted control](figures/annular_density.png)

*Surface density of the 18 annuli relative to the host, 14 accepted pilot lenses. Data: `results/annular_density.json`, script: `analysis/annular_density.py`.*

The density runs from 0.05 to 1.99 times the host's (5% to 95%: 0.51 to 1.58), while the vortex's own profile stays between 1.00 and 1.08. It is never negative, but in 3 of 14 lenses an annulus
rests on the floor that keeps it positive. In a typical lens the profile reverses direction 8 times. The pattern is visible: the control's image differs from the smeared vortex's, which has no
clumps either, with a median S/N of 11.6 (`results/annular_density_first_lenses.json`, 18 lenses).

So a response to `real − matched` could come from the vortex *or* from these rings. The protocol now says in advance how it is read beside `real − smeared`, and that their difference is
reported without a pass limit, because no evidence supports one. The control was not changed. Full table: [`CONTROL_DESIGN.md`](CONTROL_DESIGN.md).

## What this does and does not show

- **Supported for these five networks:** the twin difference is governed by the radial profile. Whether *nothing* else
  contributes is what the matched control would test.
- **Not shown:** that the networks use no substructure at all, that other architectures behave alike, or that CDM subhaloes
  are treated the same way.
- **Not shown either:** that the networks ignore the control's uneven mass. It has not been scored.
- This says the *networks* rely on radial information in *this* simulator, where every substructure class also changes the
  radial profile. It says nothing about dark matter.

## Critical review

**Strongest argument against the re-analysis.** Length changes more than the profile match. A long vortex also has most of its
mass outside the ring and fewer points near the arcs, so a network that looks for clumps *on the arcs* could react less too.
Two facts speak against that: the smeared vortex, which has no clumps, follows the same curve within 0.07 logits, and the image
difference is larger, not smaller. It is still a post-hoc split, so it needs the planned test.

**Second argument.** Real against twin, the radial light still differs by 2.3% for long vortices, two thirds of the gap for short ones, yet the response is zero. "The networks read radial light" is
therefore too simple. What disappears with length is the mass-profile mismatch, and with it one *pattern* of radial change.

**Strongest argument against the new control.** Its mass is contrived: smooth in angle but not in radius, by the amounts given under
[Weakness of this control](#weakness-of-this-control-uneven-mass), and visible in the images. A network could react to those rings. `real − matched` is therefore read
beside `real − smeared`: one fixes the light with odd mass, the other fixes the mass with slightly different light. If they
agree, that is consistent with the oddity not mattering. It does not prove it, since two side effects could cancel.

*Corrected after review: an earlier version of this paragraph gave the lowest density as 0.07 (it is 0.05), and concluded from agreement that "the oddity does not matter".*

| Question | Answer |
|---|---|
| Was the control tuned until it passed? | One revision, with the reason and unchanged criteria committed before new lenses were rendered (`0df110e`) |
| Is 14 long lenses enough for a pilot? | For a median of 0.04 against a limit of 1, yes. Not for rare failures, so the criteria are rechecked on the study's lenses |
| Could matching remove the signal itself? | Substructure's effect on radial light is removed on purpose. The question is what is left. An S/N of 13 is left |
| Is a null meaningful? | Only through the gate. The first version of `analyse.py` had none, and untrained networks received "no meaningful response". Found in the dry run and fixed before any scoring |
| Did the acceptance criteria cover this? | No. They ask for positive density, not for an even one, and the control passed as written. The criteria were not changed afterwards |
| Why no limit for the agreement of the two controls? | No measurement says how large a difference is harmless. A number chosen now would be arbitrary, so the difference is reported descriptively |
| How much new information is in the comparison? | About half. `real − smeared` is already known from Phase 4 for these networks (−0.042), so mostly the matched side is new |
| Independent units | Five networks and the lenses, crossed. Bins share networks, so their intervals are not independent |
| Are the conclusions stronger than the evidence? | "Governed by the radial profile" rests on seven bins of one simulator and one architecture |

## Next step

Post the protocol, then run both tests on new lenses. The length test uses the images of the cross-architecture study (namespace 867), scored at all lengths. The matched control needs its own set
(namespace 868). About 10 minutes of rendering for each set and 1 minute of GPU time.

Both decision rules and the sensitivity comparison are implemented and were run with untrained networks (`results/dry_run_untrained_sensitivity.json`; the earlier `dry_run_untrained.json` is kept). Applied to the Phase 4 scores, the length test gives a ratio of −0.02 (`results/length_test_phase4.json`). That checks the code only,
because the split was chosen on those scores.

## Sources

- [#865](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865) and Phase 4 at `fee9a61`; `scripts/gen_model1_distribution_shift.py`.
- P. Schneider, D. Sluse, *Mass-sheet degeneracy, power-law models and external convergence*, [arXiv:1306.0901](https://arxiv.org/abs/1306.0901),
  and *Source-position transformation*, A&A 564, A103 (2014), [arXiv:1306.4675](https://arxiv.org/abs/1306.4675). Different radial mass profiles
  can produce nearly the same images, so an Einstein radius does not fix the profile.
- S. Birrer, A. Amara, *lenstronomy*, Phys. Dark Universe 22, 189 (2018), [arXiv:1803.09746](https://arxiv.org/abs/1803.09746).

Papers were checked at abstract level, not read in full.
