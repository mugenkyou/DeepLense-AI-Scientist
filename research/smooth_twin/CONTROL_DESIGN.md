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
