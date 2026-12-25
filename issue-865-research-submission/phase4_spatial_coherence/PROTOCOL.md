# Protocol: do the CNNs use the spatial organisation of the vortex? (#865 Phase 4)

Committed to git before any trained CNN was run on a Phase 4 image. Later changes go in the
report, not here. This commit is local, so its time is self-attested.

## Question

Does the spatial organisation of the substructure carry information that the existing
`cnn_medium_s4` CNNs use, beyond the radial mass profile and the overall lensing change?

- **Hypothesis.** The CNNs recognise the line-like vortex. Breaking the line up, with every
  mass and radius kept, then *lowers* the evidence for axion.
- **Null.** Breaking it up gives no systematic change of 0.1 logits or more.

## Known beforehand

- Phase 3, ring-matched lenses: real minus smeared vortex -0.006 logits in `z_axion - z_no_sub`
  directly, and -0.026 with radial spreading. On those lenses only about 2% of the axion images
  are called axion, so a null there can be a floor effect. That is why the nominal host is
  primary here.
- Phase 1, nominal lenses (100 other groups): 63% of axion images are called axion. The axion
  log-odds are -1.31 for the vortex and -2.54 for its smooth twin, so the vortex adds about 1.2.
- Phase 4 pilot (`[360, 8660]`, 160 lenses, images only, no trained CNN): see "Lenses".
- The scorer and the analysis were debugged on the pilot with *randomised* CNNs.

## What the simulator allows

The axion substructure is 100 equal point masses at `linspace(-L, L)` on one line through the
lens centre, with random direction and `L` log-uniform from 0.03 to 3 arcsec. CDM is 25 unequal
points at uniformly random angles. So:

- A vortex is **already perfectly aligned**. No arrangement with the same radii has a larger
  second angular order. Folding it onto one side would raise the first order but move the centre
  of mass. The "more coherent" arm is therefore built **from CDM**, by putting its subhaloes on
  one line with the same masses and radii.
- New random angles for CDM draw from the distribution it came from. Its mean change is 0 for any
  model. It is a check of the pipeline, not a result.

## Arms

Only angles change. Masses, radii, host, source, shear, exposure and noise random numbers are
shared, so the mass inside every radius and the circularly averaged Einstein radius are identical.

| Arm | Vortex angles | Role |
|---|---|---|
| `orig` | the simulator's line | original |
| `rearr0-3` | each pair at +r and -r turns to its own random angle; 4 realisations | **radial-preserving rearrangement (primary)** |
| `disp` | pairs at golden-ratio angles | dispersed |
| `iid` | every point at its own random angle | other procedure; the centre of mass moves |
| `wedge30`, `wedge60` | pairs within 30 or 60 degrees of the line | partial loss of order |
| `rot0-3` | the whole line at a new random angle; 4 realisations | **control: organisation intact, position on the arcs changed** |
| `smear` | mass spread evenly around each circle | no angular structure at all (Phase 3) |
| `quad` | `smear` plus the line's quadrupole only | separates the lowest order from the finer arrangement |
| `twin` | no substructure, heavier host, same Einstein radius | scale: what the whole vortex is worth |
| `cdm_orig`, `cdm_rearr`, `cdm_line` | original, new random, aligned | coherent arm and its check |
| `rm_*` | `orig`, `rearr`, `disp`, `smear` in Phase 3's lighter host | link to Phase 3 |

`rot` is not a rotated image: the host, shear and source stay where they are. Its mean change is
0 by symmetry, since the original direction is random. Its use is the size per lens. `quad` is a
mathematical field, not a set of points.

**What cannot be held fixed:** the quadrupole and higher multipoles, point spacing, total flux
(magnification) and the radial profile of the *light*. They follow from the angles. A change in
`rearr` therefore means "the angular arrangement at fixed radial mass profile matters". It does
not isolate coherence from every other lensing property. `quad` splits off the lowest order only.

## Lenses

- `gen.seeds(group, 866)`, groups **0 to 1999**, all of them. No seed is shared with
  namespaces 1, 2, 3, 865 or 8660, or with the training seeds.
- **Primary set: half-length L >= 0.5 arcsec**, about 40% or 800 lenses. Chosen from pilot images
  alone. Median S/N of the image change from rearranging: 0.0 to 1.7 below 0.5 arcsec, 3.9 at 0.5
  to 0.8, and 11 to 18 above. For the set it is 12.7, against 13.9 for removing the vortex
  altogether. Shorter vortices cannot test the question. They are reported, never used for a null.
- One run, no interim look, no extension. A lens that cannot be rendered is listed and not
  replaced; more than 5% stops the study. No lens is dropped for its result.

## Scoring

- Five frozen CNNs, SHA-256 checked, and the ridge, which sees only the radial light profile.
- **Noisy counts, two draws (primary)**, with the simulator's own noise distribution and common
  random numbers across arms. The noiseless image is a sensitivity check.
- **Primary metric:** axion log-odds, `z_axion - log(exp z_no_sub + exp z_cdm)`, the logit of the
  predicted axion probability. A raw logit can shift without any change in the prediction. The raw
  axion logit, both margins and the probability are always reported beside it.

## Statistics

- Draws and realisations are averaged within a lens first. The lens is the unit.
- Two 95% intervals, never merged: 2,000 bootstrap resamples of the lenses, and Student-t over five
  seeds. Seeds are crossed with lenses, as all five score the same images. A combined interval
  (both variances added, t with 4 degrees of freedom) is given beside them.
- Also: median, share of lenses each way, `dz` (mean over SD between lenses), every seed.
- No p-values. No correction for multiple secondary results: they are not decisions.

## Decision rules

Smallest effect of interest: **0.1 logits**, about 8% of the 1.2 above. A contrast is

- an **effect** if both intervals exclude 0 on the same side and the mean is at least 0.1;
- a **small effect** if they exclude 0 but the mean is below 0.1;
- **no meaningful effect** if both lie inside (-0.1, 0.1);
- **inconclusive** otherwise.

**Primary:** `rearr - orig`, axion log-odds, noisy, L >= 0.5, nominal host. It is **robust** if
`disp`, `iid`, `smear`, the noiseless images and the raw axion logit all exclude 0 with the same
sign, and 3x supersampled renders of groups 0 to 299 have the same sign.

**Answer to the question**

| Primary | Answer |
|---|---|
| no meaningful effect, or small effect | no |
| inconclusive, or not robust | inconclusive |
| robust effect above 0 | predictions change, but not as recognising the vortex would |
| robust effect below 0, and `quad - orig` is an effect below 0 | yes, beyond the quadrupole |
| robust effect below 0, otherwise | only through the quadrupole, a low-order lensing property |

**Secondary, never promoted**

1. Size per lens regardless of sign, for `rearr` against `rot`, in logits and per unit S/N. It uses
   products of two CNNs on two noise draws, so noise does not add to it. Equal sizes mean that the
   CNNs react to where the perturbation falls, not to its organisation.
2. `cdm_line - cdm_orig`: does aligning CDM raise the axion evidence?
3. Dose response over `wedge30`, `wedge60`, `rearr`; by L; by angle from the shear axis.
4. Ridge baseline on the same images, and the held-out R2 of the per-lens change on the change in
   the radial light profile: how much is explained by radial light alone.
5. Out of distribution: Mahalanobis distance to the nearest training class in the CNNs' 256 pooled
   features, fitted on even groups and measured on odd ones, against that of `orig`.
6. Class shares, changed predictions, agreement between seeds, AUC of `orig` against each arm.
7. The ring-matched host.

## Size and time, estimated from the pilot

27 images per lens, each as two noisy and one noiseless input: 162,000 inputs for 2,000 lenses, and
24,300 for the supersampled set, times five CNNs. Rendering about 40 minutes on the CPU, scoring
about 25 minutes on the RTX 3050 Ti at 110 inputs per second, about 7 GB of renders on disk.
