# Protocol: does anything of the vortex response survive a radial-light match?

**Status: draft for review on #865. No network has been scored on the matched control.**

**Question.** Phase 4 found real vortex minus smooth twin = +0.689 logits for five `cnn_medium_s4` networks. How much is left
against a smooth control with the same Einstein radius *and* the same radial light?

| Item | Choice |
|---|---|
| Primary contrast | `real − matched`, axion log-odds, mean of two noise draws |
| Control | `positive` of [`CONTROL_DESIGN.md`](CONTROL_DESIGN.md): standard host plus 18 smooth circular annuli, positive mass |
| Networks | the five #360 checkpoints of Phases 3 and 4, by SHA-256; TF32 off |
| Lenses | `gen.seeds(group, 868)`, groups 0 to 1199, vortices with L ≥ 0.5″, about 460. One run, no extension |
| Exclusions | a lens whose fit fails, has negative density or misses the Einstein radius by 0.001″ is listed. Above 5% the study stops |
| Statistics | one 95% interval over networks and lenses (`analysis/crossed.py`) |

**Decision**

1. *Gate:* `real − twin` has a 95% interval above 0, else "not assessable".
2. `real − matched` within ±0.1 logits (two one-sided tests, 5%): **the networks show no meaningful response beyond radial light.**
3. Different from 0 and at least 0.1 in size: **they respond to the vortex beyond radial light** (or against it, if negative).
4. Otherwise inconclusive.

**Planned secondary**

- *Length test, confirming the exploratory result of this report:* `real − twin` for L ≥ 1.8″ is within ±15% of its value for
  L < 0.25″. It uses the images of the cross-architecture study (`render.py`, namespace 867, 1,200 groups), no fitted control, scored with
  `--min-length 0`. Rule: `length_test` in `analysis/analyse.py`, two one-sided tests at 5% with four degrees of freedom. If the networks do not respond to short vortices, it is not assessable.
- `matched − twin` (what radial light alone is worth), `real − smeared`, noiseless images, the ridge.

**Required image checks on the study's own lenses, before scoring:** the six criteria of `CONTROL_DESIGN.md`.
