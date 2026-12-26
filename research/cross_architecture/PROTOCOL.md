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
| Confirmatory (Holm over 4) | `cnn_medium_s4_ep60`, `resnet_small_s4_ep60`, `c4_equiv_matched_ep60`, `hybrid_matched_256_ep60` |
| Descriptive | `ref_cnn_ep25_mps` (link to Phases 3 and 4), `cnn_medium_s4_ep25_t4`, `c4_equiv_small_ep60` |
| Baseline | radial ridge of #360, shown beside every result |

The hybrid stays in the family although #945 shows it had not finished training. If it does not respond to the vortex,
the gate below says so.

## Lenses

- `gen.seeds(group, 867)`, groups 0 to 1199, standard host. `results/seed_check.json`: no seed is shared with earlier
  namespaces, the #731 holdout `[731, 1]` or the training streams.
- Only vortices with half-length **L ≥ 0.5″** are scored, about 39% or 460 lenses. The limit is Phase 4's.
- One run, no interim look, no extension. A lens that fails to render is listed, not replaced. More than 5% stops the study.
- Four images per lens: `no_sub`, `twin` (no substructure, heavier host, same Einstein radius), `real`, `smear`.

## Statistics

- Networks and lenses are crossed: all five networks score the same lenses. `analysis/crossed.py` treats both as random
  and gives **one** 95% interval over both. In simulation it covers the truth 93 to 95% of the time.
- Holm correction over the four confirmatory arms, separately for each of the three tests below, at 5%.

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

**Answer.** The finding *generalises* if ResNet and C4 both get "no meaningful effect" or "small against the vortex
response". It *does not generalise* if any assessable arm shows an arrangement effect. Otherwise it is open, and the report
says for which arms.

**Why two limits.** On standard images the 60-epoch ResNet's logits are about 1.7 times and C4's about 2.2 times as spread
as the Phase 4 networks' (`results/blind_scale.json`). With 0.1 logits alone, a C4 network behaving *exactly* like the
Phase 4 ones would be called "no meaningful effect" about 2% of the time (`figures/design.png`).

## Secondary, never promoted

Noiseless images; `real − twin` and `smear − twin`; the ridge; the descriptive arms. No comparison *between* architectures
is tested: five seeds each cannot support one.

## Checks before the run counts

- Renders of 20 Phase 4 lenses are bit-identical to the stored ones.
- The loader reproduces all 35 nominal confusion matrices of #945.
- TF32 is off, and CPU and GPU logits differ by less than 0.005 on 30 images per network.
- `score.py` refuses trained networks without the URL of the public protocol comment.

## Cost

About 10 minutes of CPU rendering and 10 minutes of scoring on an RTX 3050 Ti laptop GPU.
