# What is the smooth-twin difference made of?

27 December 2026 · branch `research/smooth-twin-control` from `main` at `2faba7a`

## Summary

1. **From data already published (exploratory):** the +0.689 logits between a real vortex and Phase 4's smooth twin follow the
   mismatch in the *radial mass profile*, not the presence of substructure. For vortices longer than 1.8″, where the two
   profiles agree, the five networks barely react: −0.033 [−0.070, 0.004]. The images still differ clearly there, with a
   median S/N of 16. For the shortest vortices, which act as one central point mass, the response is largest: +1.74.
2. **A better control now exists.** It matches the radial light to a median of 0.04 noise units, against 6.6 for the Phase 4 twin,
   with the same Einstein radius. It passed criteria written down before it was rendered. The first four candidates did not.
3. **It has not been scored.** The protocol waits for review on #865.

| Stage | State |
|---|---|
| 1. Literature and repository | complete |
| 2. Experimental design | complete, needs maintainer review |
| 3. Implementation | complete |
| 4. Validation | complete, on images and with untrained networks |
| 5. Measurements | re-analysis complete; new scoring **not started** |
| 6. Independent reproduction | not done |
| 7. Research review | [`INTERNAL_CRITICAL_REVIEW.md`](INTERNAL_CRITICAL_REVIEW.md) |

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

The split was chosen after Phase 4's results were known. The protocol contains a test of it on new lenses.

## Building the control

![Radial-light mismatch of each control](figures/control_match.png)

*Pilot lenses with L ≥ 0.5″: 18 from namespace 8680, 14 from 8681. Ring S/N: root of summed squared ring-mean differences in noise
units. Data: `results/pilot_controls.json`, `results/pilot2_controls.json`.*

| Control | Median ring S/N (limit 1) | Total light, 90th percentile (limit 1%) | Difference left, S/N (at least 5) | Accepted |
|---|---:|---:|---:|---|
| Phase 4 twin | 5.2 / 6.6 | 2.7% / 2.9% | 15.4 / 14.1 | no |
| Smeared vortex | 3.6 / 2.3 | 0.9% / 0.6% | 15.1 / 11.6 | no |
| Power-law host | 4.1 | 0.4% | 15.2 | no |
| 9 annuli | 2.5 | 0.5% | 14.6 | no |
| **18 positive annuli** | **0.04** | **0.01%** | **13.4** | **yes** |

Two values are first and second pilot. **The first round failed.** A follow-up fit (`results/fit_limit.json`) showed that 9
annuli cannot do better, and that 18 can, but with negative mass. Revision 2 kept the criteria, required positive mass, and was
judged on new lenses. No network was used at any point.

## What this does and does not show

- **Supported for these five networks:** the twin difference is governed by the radial profile. Whether *nothing* else
  contributes is what the matched control would test.
- **Not shown:** that the networks use no substructure at all, that other architectures behave alike, or that CDM subhaloes
  are treated the same way.
- This says the *networks* rely on radial information in *this* simulator, where every substructure class also changes the
  radial profile. It says nothing about dark matter.

## Next step

Post the protocol, then score `real − matched` on new lenses: about 10 minutes of rendering and 1 minute of GPU time.

## Sources

- [#865](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865) and Phase 4 at `fee9a61`; `scripts/gen_model1_distribution_shift.py`.
- P. Schneider, D. Sluse, *Mass-sheet degeneracy, power-law models and external convergence*, [arXiv:1306.0901](https://arxiv.org/abs/1306.0901),
  and *Source-position transformation*, A&A 564, A103 (2014), [arXiv:1306.4675](https://arxiv.org/abs/1306.4675). Different radial mass profiles
  can produce nearly the same images, so an Einstein radius does not fix the profile.
- S. Birrer, A. Amara, *lenstronomy*, Phys. Dark Universe 22, 189 (2018), [arXiv:1803.09746](https://arxiv.org/abs/1803.09746).

Papers were checked at abstract level, not read in full.
