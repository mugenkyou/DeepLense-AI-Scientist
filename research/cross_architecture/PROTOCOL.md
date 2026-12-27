# Protocol: does the missing arrangement effect hold for other architectures?

**Status: draft for review on #865. No trained network has been scored on any study image.**
It takes effect once it is posted on the issue and the maintainer agrees. Later changes go in the report as deviations.

## Question

Phases 3 and 4 of #865 found no meaningful average difference between the real axion vortex and the same masses
smeared around circles, for five `cnn_medium_s4` networks. Does that hold for other architectures?

## Primary contrast (one)

`real − smear`, in axion log-odds, `z_axion − log(exp z_no_sub + exp z_cdm)`, on the same lens, averaged over two
noise draws. Smearing keeps every mass and radius, so the mass inside every radius is unchanged. It removes two things
at once, the line and the graininess of 100 points; this study does not separate them.

## Networks

Files are identified by the SHA-256 values in `analysis/checkpoints.json`, copied from #945. Five training seeds each.

| Role | Arm |
|---|---|
| **Confirmatory** (Holm over these 2) | ResNet `resnet_small_s4_ep60`, C4 `c4_equiv_matched_ep60` |
| **Reference** (unadjusted) | CNN: `cnn_medium_s4_ep60` (same 60 epochs) and `ref_cnn_ep25_mps` (the networks of Phases 3 and 4) |
| **Exploratory** (unadjusted) | hybrid `hybrid_matched_256_ep60` |
| Descriptive | `cnn_medium_s4_ep25_t4`, `c4_equiv_small_ep60` |
| Baseline | radial ridge of #360, shown beside every result |

**Why the CNN is not in the family.** It was studied before, so it cannot show that the finding extends to a *new* architecture. It shows
whether the earlier finding returns on these lenses.

**Why the hybrid is exploratory.** Its training was not finished, as #945 also says. From the release metadata (`results/training_status.csv`):

| Arm, 5 seeds | Training accuracy | Validation accuracy | Stalled to epoch 15 |
|---|---|---|---|
| ResNet | 90–91% | 87–88% | 0 of 5 |
| C4 | 99.9–100% | 90–91% | 0 of 5 |
| CNN, 60 epochs | 91–92% | 85–90% | 0 of 5 |
| Hybrid | 56–67% | 54–62% | **5 of 5** |

**Passing the gate would not change that.** The gate below asks one thing: does this checkpoint react to the vortex? A half-trained network can react, for example to
overall mass, before it has learned anything finer. Its result would describe these five files, not the hybrid architecture, and further
training could change it either way. The hybrid is still scored and reported in full. It could become confirmatory only in a new protocol, with networks
whose training has levelled off by a rule fixed in advance.

## Lenses

- `gen.seeds(group, 867)`, groups 0 to 1199, standard host. `results/seed_check.json`: no seed is shared with earlier
  namespaces, the #731 holdout `[731, 1]` or the training streams.
- Only vortices with half-length **L ≥ 0.5″** are scored, about 39% or 460 lenses. The limit is Phase 4's.
- One run, no interim look, no extension. A lens that fails to render is listed, not replaced. More than 5% stops the study.
- Four images per lens: `no_sub`, `twin` (no substructure, heavier host, same Einstein radius), `real`, `smear`.

## Statistics

- Networks and lenses are crossed: all five networks score the same lenses. `analysis/crossed.py` treats both as random
  and gives **one** 95% interval over both. In simulation it covers the truth 93 to 95% of the time.
- **Holm family: ResNet and C4, nothing else.** There are three tests: the absolute limit, the relative limit, and a difference from 0. Holm runs over the two arms separately
  for each. The smaller p-value is doubled, the larger is kept (or raised to the smaller one's adjusted value), and each is compared with 5%.
- An arm that fails the gate **stays in the family**, so the correction does not depend on the outcome.
- The gate is a condition and is not corrected.
- The reference and exploratory arms go through the same rules with **unadjusted** p-values, saved as `unadjusted_*`. For ResNet and C4 the report gives the Holm value (`holm_*`) and the raw one (under `arms`).
- **This is less strict than the first draft for ResNet and C4.** That draft corrected over four arms, so its smallest p-value was multiplied by 4, now by 2.
  That makes both "no meaningful effect" and "arrangement effect" easier to reach. The change was made before any scoring, because of what each arm can show. The limits of 0.1 logits and 15% did not change.

## Decision rules

1. **Gate.** `real − twin` must have a 95% interval above 0. Otherwise the arm is *not assessable*: a network that does
   not react to the vortex cannot show whether its arrangement matters.
2. **Absolute limit.** `real − smear` lies within ±0.1 logits (two one-sided tests). Phase 4's limit.
3. **Relative limit.** `|real − smear|` is below 15% of `real − twin`, tested as two linear contrasts, so no ratio is formed.
   0.1 logits was 15% of the vortex response in Phase 4.

| Gate | Absolute | Relative | Verdict |
|---|---|---|---|
| fails | | | not assessable |
| passes | met | met | **no meaningful arrangement effect** |
| passes | any | not met, differs from 0, mean at least 0.1 | **arrangement effect** |
| passes | not met | met | small against the vortex response, not shown to be within 0.1 logits |
| passes | met | not met | within 0.1 logits, but not small against a weak response |
| passes | not met | not met | inconclusive |

**Answer**, from ResNet and C4 only (`answer` in `analysis/analyse.py`):

1. *Does not generalise* if either shows an arrangement effect.
2. *Generalises to ResNet and C4* if both get "no meaningful effect" or "small against the vortex response", and neither CNN reference arm shows an
   arrangement effect. If one does, the earlier finding did not return on these lenses, and the answer is *open*.
3. *Open* otherwise, and the report says for which arm.

A reference arm can only hold back "generalises"; it cannot produce it. The hybrid cannot change the answer in either direction. "Generalises" means these
two architectures at this size, training set and simulator, not all architectures.

**Why two limits.** On standard images the 60-epoch ResNet's logits are about 1.7 times and C4's about 2.2 times as spread
as the Phase 4 networks' (`results/blind_scale.json`). With 0.1 logits alone, a C4 network behaving *exactly* like the
Phase 4 ones would be called "no meaningful effect" about 4% of the time, and ResNet about 26% (`results/design_simulation_two_arms.json`; 2% and 18% with the
first draft's four arms, `figures/design.png`).

## Secondary, never promoted

Noiseless images; `real − twin` and `smear − twin`; the ridge; the reference, exploratory and descriptive arms. No comparison *between* architectures
is tested: five seeds each cannot support one.

## Checks before the run counts

- Renders of 20 Phase 4 lenses are bit-identical to the stored ones.
- The loader reproduces all 35 nominal confusion matrices of #945.
- TF32 is off, and CPU and GPU logits differ by less than 0.005 on 30 images per network.
- `score.py` refuses trained networks without the URL of the public protocol comment.

## Cost

About 10 minutes of CPU rendering and 10 minutes of scoring on an RTX 3050 Ti laptop GPU.
