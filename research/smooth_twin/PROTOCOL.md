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
- `matched − twin` (what radial light alone is worth), noiseless images, the ridge.

## Sensitivity analysis: could the control's own mass pattern move the networks?

The control matches the radial light with an uneven ring pattern of mass (see "Annular density" in `CONTROL_DESIGN.md`). The networks might react to that pattern. The smeared
vortex checks this from the other side:

| Control | Same as the real vortex | Differs, besides the vortex's structure |
|---|---|---|
| `matched` | radial light | uneven radial mass |
| `smear` | radial mass, with no added rings | slightly different radial light |

**What is reported,** on the same lenses, draws and networks: `real − matched`, `real − smeared`, and their difference, which is exactly `smeared − matched`, each with its
95% interval, per network and with the ridge.

**How it is read.** Each contrast gets the outcome of the primary rule above: within the limit, higher, lower or undecided. The same gate applies.

| `real − matched` | `real − smeared` | Reading |
|---|---|---|
| within | within | The controls **agree**. This is what is expected if the control behaves as intended: neither its rings nor the light left by smearing moves the networks noticeably |
| higher (or lower) | the same | The controls **agree** on a response to more than radial mass or light. Any difference in size is reported |
| higher or lower | within | They **disagree**. The response may come from the control's rings. It is not credited to the vortex |
| within | higher or lower | They **disagree**. The light left by smearing may matter, or the rings may hide a response. "No response beyond radial light" is then stated for this control only |
| opposite signs | | They **disagree**, and neither contrast is interpreted alone |
| any undecided | | No statement about agreement |

**No limit is set for `smeared − matched`.** Nothing measured so far says how large a difference would be harmless. The 0.1-logit limit stands for a vortex response that is too small to matter,
not for the error of a control. So the difference is **reported descriptively**, and "agree" means the same outcome under the existing rule, not proven equality.

**What this cannot show**

- Agreement does not prove that the control is free of side effects: two could cancel, and the contrasts share the real image, so they are not independent.
- One half is partly known. Phase 4 gave `real − smeared` = −0.042 [−0.068, −0.015] for these same networks at L ≥ 0.5″. "Within" is therefore expected there, and the new
  information is mainly in `matched`.
- The primary verdict is computed as fixed above, whatever the controls say. Disagreement limits what may be concluded from it.

Code: `sensitivity` in `analysis/analyse.py`.

**Required image checks on the study's own lenses, before scoring:** the six criteria of `CONTROL_DESIGN.md`. The annular density and the image differences between controls are also reported for these lenses
(`analysis/annular_density.py`). They are descriptive and exclude no lens.
