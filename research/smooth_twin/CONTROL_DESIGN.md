# Design of a better-matched smooth control

**Written and committed before any candidate control was rendered.** Results are added in `FINAL_REPORT.md`, not here.

## The problem with the Phase 4 twin

The twin is the simulator's own elliptical isothermal host, made heavier until its Einstein radius equals that of the lens
with the vortex. One number is matched. The vortex is 100 equal masses at even spacing along a line of half-length L, so
its mass inside radius r grows as r/L up to L and is constant beyond. The twin's extra mass grows as r everywhere. The two
agree only where r is below L. For L shorter than the ring, the twin has the right mass at the ring and the wrong mass inside and
outside it, which moves and rescales the arcs. An equal Einstein radius therefore does not give an equal radial light profile.

## Candidates

All keep the source, shear, host ellipticity and centre, exposure and noise random numbers of the lens. All have the Einstein
radius R of the lens with the vortex, defined as in #360: R = h + M(R)/R.

| Name | Extra mass | Free parameters |
|---|---|---|
| `twin` | heavier isothermal host (Phase 4) | 0 |
| `smear` | the vortex's masses spread around their circles | 0; matches the radial **mass** profile exactly |
| `slope` | none; host becomes an elliptical power law, normalised to R | 1: slope, fitted to the radial **light** |
| `annuli` | standard host plus 9 smooth circular annuli, total fixed by R | 8: fitted to the radial **light** |

`annuli` starts from the vortex's own radial mass and is pulled weakly towards it. Inside each annulus the mass per unit
radius is constant, like the host's.

**What is fitted.** Only the noiseless mean light in the ridge baseline's 3-pixel rings, weighted by the expected pixel noise.
No network, trained or not, is used to build, choose or accept a control.

## Acceptance criteria

Pilot: 48 lenses of namespace `[360, 8680]`, all lengths. Criteria apply to the lenses with L ≥ 0.5″. "Ring S/N" is the
root of the summed squared ring-mean differences in units of their noise.

1. Einstein radius within 0.001″ of the target in every lens.
2. Ring S/N against the vortex image: median at most 1, and at most 2 in 90% of lenses. A difference below 1 cannot be seen in
   the radial profile of one noisy image.
3. Total light within 1% in 90% of lenses.
4. The difference that is left, summed over pixels, has a median S/N of at least 5. Otherwise nothing is left to detect.
5. Total surface mass density stays positive everywhere (`annuli`), or slope between 1.5 and 2.5 (`slope`).
6. At most 5% of lenses fail to fit.

If several candidates pass, the one with the fewest free parameters is used. If none passes, that is the result, and no scoring is proposed.

## What no control can do

Substructure changes the light in every ring, not only its angular pattern. A control with the same radial light must
therefore have a slightly different radial mass profile, and the reverse. `smear` fixes the mass, `annuli` fixes the light.
A network that gives the same answer against both is not sensitive to that choice.

---

## Revision 2, written after the first pilot and before the second

First pilot (`[360, 8680]`, 18 long lenses): **no candidate passed.** Best was `annuli`, with a median ring S/N of 2.5 against
a limit of 1. A follow-up fit showed that 9 annuli cannot do better, and that 18 can (0.16), but with negative mass in places.

One new candidate, `positive`: 18 annuli, with the total surface density held at or above 5% of the host's by a penalty.
Same light fit, same Einstein radius, 17 free parameters. **The criteria are unchanged.** It is judged on 48 new lenses,
`[360, 8681]`. This is the last revision in this round: if it fails, no new control is proposed.

---

## Annular density, added after review

**New diagnostics of the existing fits.** Nothing above was changed: not the control, its criteria or its acceptance. No image was rendered and no network was used.
Script: `analysis/annular_density.py`. Data: `results/annular_density.json` (the 14 long lenses the control was accepted on) and `results/annular_density_first_lenses.json`
(the 18 of namespace 8680, from their saved renders).

Density here is the surface density averaged around the circle, as a multiple of the host's at the same radius. 1 is the host alone. It is constant inside each of the 18 annuli.

![Annular density of the fitted control](figures/annular_density.png)

| All annuli of all lenses | Control, 14 lenses | Vortex itself, same 14 | Control, first 18 |
|---|---:|---:|---:|
| Minimum | 0.050 | 1.000 | 0.050 |
| 5% quantile | 0.51 | 1.00 | 0.43 |
| 25% quantile | 0.95 | 1.00 | 0.89 |
| Median | 1.01 | 1.01 | 1.02 |
| Mean | 1.01 | 1.02 | 1.02 |
| 75% quantile | 1.08 | 1.03 | 1.12 |
| 95% quantile | 1.58 | 1.06 | 1.67 |
| Maximum | 1.99 | 1.08 | 2.05 |
| Standard deviation | 0.31 | 0.02 | 0.35 |
| Mean distance from the host | 0.19 | 0.02 | 0.23 |
| Negative or zero | 0 of 252 | 0 of 252 | 0 of 324 |
| Lenses with an annulus at the 5% floor | 3 of 14 | 0 | 5 of 18 |
| Median jump between neighbours | 0.17 | 0.00 | 0.24 |
| Largest jump between neighbours | 1.94 | 0.07 | 2.00 |
| Median reversals per lens (up then down, both over 0.1) | 8 | 0 | 9 |

Values for each annulus are in the files. The unevenness is largest between about 0.4″ and 0.9″.

**The control does introduce artificial radial features.**

- **Zigzag.** Neighbouring annuli swing up and down, by up to twice the host's density, where the vortex's own profile is nearly flat. The mean and median hide this, because the swings cancel.
- **The floor is active.** In 3 of 14 lenses an annulus rests on the 5% floor. There, positive mass comes from the penalty and not from the light. Without it, the fit used negative mass
  (`results/fit_limit.json`).
- **Steps.** Density jumps at the same 17 radii in every lens. In most annuli about half the lenses lie above the host, so the direction varies. There is an
  exception beside the Einstein ring: at 1.25–1.375″ only 3 of the first 18 lenses lie above, and at 1.375–1.5″ 15 of 18. In the 14 accepted lenses it is 5 and 8 of 14. A pattern that repeats
  between lenses would be easier for a network to react to.
- **It shows in the images.** The control and the smeared vortex are both without clumps, yet their noiseless images differ with a median S/N of 11.6 (2.9 to 24.7) in the first 18 lenses. For
  comparison, real against matched is 16.5 and real against smeared 15.1. Part of the 11.6 is the smeared vortex's own light mismatch (ring S/N 3.6 in the median).

**What the criteria missed.** Criterion 5 asks only for positive density. None limits unevenness, and criterion 4 counts the control's own pattern as "difference left". The control passed the rules as written.
They do not show that its mass is realistic, and it is not: it is a fitting device.

**What follows.** `real − matched` alone cannot separate the vortex from the control's rings. The protocol therefore reads it beside `real − smeared`.
