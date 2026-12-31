# Combined protocol for #865: architectures and vortex length

**Status: draft for maintainer approval on [#865](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865). Nothing in it has been measured yet.**
No trained network has been scored on the lenses of this study, and none will be before the maintainer's OK. Later changes go in the report as deviations.

It joins two drafts, as agreed on [28 December](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865#issuecomment-8137352926) and requested on [31 December](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865#issuecomment-8263215478): the [cross-architecture draft][A] (`0c67ea1`) and the length test of the [smooth-twin draft][B] (`49887d7`). Limits, gates and rules are carried over unchanged. Section 11 gives the source of each choice, and section 12 lists what is still open.

"Phase 3" and "Phase 4" below always mean the phases of #865, not Phase 4 of #731.

## 1. Questions

| | Study A: architectures | Study B: vortex length |
|---|---|---|
| Question | Phases 3 and 4 found no meaningful average difference between a real axion vortex and the same masses smeared around circles, for five CNNs. Does that hold for ResNet and C4? | Does the response of those five CNNs to a vortex become negligible, below 15% of the short-vortex response, when the vortex is long? |
| Hypothesis | `real − smeared` is small for ResNet and C4 too | The mean `real − twin` for long vortices is close to zero: smaller in size than 15% of its mean for short vortices |
| Primary contrast | `real − smeared` | `real − twin`, long against short |
| Networks | ResNet and C4 decide | the five networks of Phases 3 and 4 |
| Status | first primary question | second primary question, with its own rule |

**Why length matters.** The twin's extra mass grows with radius everywhere, the vortex's only up to its half-length L. Their radial mass profiles therefore agree only when L reaches past the Einstein ring (about 1.3″). A network that recognises a line or clumps should still respond to long vortices. One that follows the radial mass profile should respond little or not at all.

## 2. Images and score

Each lens is rendered four times, with the same source, shear, host shape, exposure and noise random numbers.

| Image | Content |
|---|---|
| `no_sub` | the simulator's lens without substructure |
| `twin` | no substructure, with a heavier host, so that the Einstein radius equals that of `real` |
| `real` | the simulator's axion vortex: 100 equal point masses on a line through the centre |
| `smeared` (`smear` in the code) | the same masses, each spread evenly around the circle of its radius |

`twin` is Phase 4's smooth twin. It is needed for both gates and for Study B. **The matched control, fitted to the radial light, is not part of this protocol:** no image, contrast or analysis uses it.

- **Score:** axion log-odds, `z_axion − log(exp z_no_sub + exp z_cdm)`, averaged over two noise draws per lens.
- **Baseline:** the radial ridge of #360, which sees only the mean light per ring, is shown beside every contrast. It decides nothing.

### Reading `real − smeared`

Smearing keeps the mass inside every radius. It removes two things at once, the line and the graininess of 100 points, and this protocol does not separate them.

| Result | Meaning |
|---|---|
| Positive | The real arrangement raises the axion score, compared with the same masses on circles |
| Negative | The real arrangement lowers it |
| Negligible (**Study A only**) | The verdict "no meaningful arrangement effect" of section 5: the average difference is within both limits, but not necessarily zero. Single lenses may still change, and it does not show that the network sees no substructure |

- **In Study A** it is the primary contrast, judged by the rule in section 5.
- **In Study B** it is reported beside `real − twin`, for short and for long vortices, with a 95% interval, each network's value and the ridge. It is descriptive: it has no limit and no verdict of its own, and it cannot change the verdict of the length test. An interval that includes 0 is not evidence of no difference. For short vortices it must be close to 0, because there is almost no arrangement to smear, so only the long group is informative.

## 3. Networks

Five training seeds (0 to 4) per arm. Files are identified by SHA-256 (section 10).

| Role | Arm | Can it change the answer of Study A? |
|---|---|---|
| **Confirmatory** (Holm over these two) | ResNet `resnet_small_s4_ep60`, C4 `c4_equiv_matched_ep60` | yes, they decide it |
| **Reference** (unadjusted) | CNN `cnn_medium_s4_ep60`, and `ref_cnn_ep25_mps`, the networks of Phases 3 and 4 | only by holding back "generalises" |
| **Exploratory** (unadjusted) | hybrid `hybrid_matched_256_ep60` | no |
| Descriptive (no verdict) | `cnn_medium_s4_ep25_t4`, `c4_equiv_small_ep60` | no |

- **The CNN is a reference** because it was studied before. It shows whether the earlier finding returns on these lenses, not whether it extends to a new architecture.
- **The hybrid is exploratory** because its training was unfinished: all five runs stalled up to epoch 15 and ended at 56–67% training accuracy ([#731 results][R731]). Passing the gate would not change its role.
- **Study B uses only `ref_cnn_ep25_mps`**, the five #360 checkpoints.

## 4. Lenses

- **Seeds:** `SeedSequence([360, 867, group])`, groups 0 to 1199, through `gen.seeds(group, 867)`, with the standard host. The noise uses `default_rng([865, 4, 867, group, draw])`, draws 0 and 1.
- **New lenses:** none of the 4,800 seeds is shared with the #360 or earlier #865 namespaces, the #731 holdout `[731, 1]` or the documented training seeds ([check][SEEDS]).
- **Selection** uses only the vortex half-length L, which is known from the simulation and not from any score:

| Study | Lenses used | Expected number |
|---|---|---:|
| A | L ≥ 0.5″ | about 467 |
| B, short | L < 0.25″ | about 562 |
| B, long | L ≥ 1.8″ | about 135 |

The expected numbers scale Phase 4's counts (778, 937 and 225 of 2,000) to 1,200 lenses. The real ones will be reported. Lenses with 0.25″ ≤ L < 1.8″ do not enter the length test.

- **One run**, with no interim look and no extension.
- **Exclusions:** only a lens that fails to render. It is listed and not replaced. If more than 5% fail, the study stops. No lens is dropped because of its score.
- **The studies are not independent.** They share the images, and the long vortices of Study B are also scored by the same five networks in Study A.

## 5. Study A: decision rule

**Interval.** All five networks of an arm score the same lenses, so networks and lenses are crossed. One 95% interval covers both ([`crossed.py`][CROSSED]). In simulation it covered the truth 93 to 95% of the time.

**Three conditions per arm**

1. **Gate:** the 95% interval of `real − twin` lies above 0. Otherwise the arm is *not assessable*: a positive response to the vortex was not established, so a small `real − smeared` could not be interpreted. This does not show that the network has no response.
2. **Absolute limit:** `real − smeared` lies within ±0.1 logits (two one-sided tests, 5%).
3. **Relative limit (15%):** `|real − smeared| < 0.15 × (real − twin)`, tested as two linear contrasts, so that no ratio is formed.

**Why 15%.** It is Phase 4's limit of 0.1 logits as a share of the vortex response there (0.1 of 0.689 is 14.5%). It keeps networks with larger logits comparable. On standard images, the logits of ResNet and C4 are about 1.7 and 2.2 times as spread as those of the Phase 4 networks ([data][SCALE]).

**Holm correction.** The family is ResNet and C4, nothing else. Holm runs over these two arms separately for each of three tests: the absolute limit, the relative limit, and a difference from 0. The smaller p-value is doubled, and the larger is kept, or raised to the smaller one's adjusted value. An arm that fails the gate **stays in the family**. The gate itself is not corrected. The reference and exploratory arms go through the same rule with unadjusted p-values, marked as such.

| Gate | Absolute | Relative | Verdict for the arm |
|---|---|---|---|
| fails | | | not assessable |
| passes | met | met | **no meaningful arrangement effect** |
| passes | any | not met, and differs from 0 with a mean of at least 0.1 in size | **arrangement effect** |
| passes | not met | met | small against the vortex response, not shown to be within 0.1 logits |
| passes | met | not met | within 0.1 logits, but not small against a weak response |
| passes | not met | not met | inconclusive |

If two rows fit, the arrangement-effect row comes before the ones below it.

**What "arrangement effect" means.** A difference from 0 was detected, and its *estimated* size is at least 0.1 logits. It does not prove that the true effect exceeds 0.1 logits or 15% of the vortex response.

**Answer to Study A**

1. *Does not generalise to both architectures*, if ResNet or C4 shows an arrangement effect. One is enough, and the report names which.
2. *Generalises to ResNet and C4*, if both get "no meaningful arrangement effect" or "small against the vortex response", and neither CNN reference arm shows an arrangement effect.
3. *Open* otherwise. The report says which arm is the reason.

## 6. Study B: decision rule

Let *short* and *long* be the mean `real − twin` of the two length groups, over the five networks.

1. **Gate:** the 95% interval of *short* (networks and lenses crossed) lies above 0. Otherwise the test is *not assessable*: a positive response to short vortices was not established, which does not show that there is none.
2. **Test:** `−0.15 × short < long < 0.15 × short`, as two one-sided tests at 5%, both of which must pass.

Each test uses the five per-network values of `long + 0.15 × short` or `0.15 × short − long`. Its variance is the variance between networks divided by 5, plus the lens variance of both groups. It has 4 degrees of freedom. The lens part is partly counted twice, which makes the test conservative ([`length_test`][LENGTH]).

| Gate | Test | Verdict |
|---|---|---|
| fails | | not assessable |
| passes | both pass | **confirmed: the response to long vortices is smaller in size than 15% of the response to short ones** |
| passes | otherwise | not confirmed |

**"Confirmed" does not mean exactly zero,** and not necessarily within Study A's 0.1 logits. With Phase 4's short response of +1.735, the limit would be about 0.26 logits.

This limit is relative to the response to *short vortices*, while the one in Study A is relative to each arm's own response at L ≥ 0.5″. The 0.1-logit limit is not part of Study B's rule.

**`real − smeared`** is reported for both length groups as a descriptive comparison, without a verdict.

**The two questions stay separate.** Study B is not in the Holm family, neither study's verdict can change the other's, and both are reported whatever they show. No correction is applied across the two (section 12, point 1).

## 7. What the outcomes would mean

| Outcome | It means | It does not mean |
|---|---|---|
| A: generalises | For these ResNet and C4 networks, the arrangement hardly matters to what they use | that they see substructure (`twin` also differs in host mass and radial light), or that all architectures behave this way |
| A: does not generalise to both | An arrangement effect was detected in ResNet, C4 or both, and the report names which. It comes from the line, the graininess, or both | that both architectures show it, that the true effect exceeds a limit, or which of the two features causes it |
| A: not assessable | A positive response to `real` against `twin` was not established | that the arm has no response, or that the arrangement has no effect |
| A: inconclusive or open | The data do not settle it | that there is no effect |
| B: confirmed | The long response is smaller in size than 15% of the short one, where the radial mass profiles agree, as expected from networks that follow that profile | that the response is exactly zero or within 0.1 logits, or proof of the cause, since length also changes where the mass sits and how many points lie near the arcs |
| B: not confirmed | The long response was not shown to be smaller than 15% of the short one | that it exceeds the limit. This rule cannot tell a remaining response from too much uncertainty, so the estimates and intervals are reported without a further verdict |
| B: not assessable | A positive response to short vortices was not established | that the networks have no response |

Failed, inconclusive and unexpected outcomes are reported as fully as the others.

**Secondary results, never promoted:** `real − smeared` in Study B for both length groups, noiseless images, `smeared − twin`, the ridge, and the reference, exploratory and descriptive arms. No comparison *between* architectures is tested, because five seeds per arm cannot support one.

## 8. What is already known

### Measured before, for the five `ref_cnn_ep25_mps` networks only

**Phase 3** ([page][P3]): 1,000 lenses, namespace 865, lighter ring-matched host, margin `z_axion − z_no_sub`. The angular effect is the change when the vortex's light is spread around each ring along the smooth lens's light.

| Contrast | Mean (logits) | 95% over lenses | 95% over training seeds |
|---|---:|---|---|
| Angular effect, real vortex | +0.252 | [0.209, 0.295] | [0.172, 0.333] |
| Angular effect, smeared vortex | +0.279 | [0.262, 0.295] | [0.213, 0.344] |
| Difference of the two (arrangement) | −0.026 | [−0.067, 0.013] | [−0.052, −0.000] |
| Direct, real − smeared | −0.006 | [−0.021, 0.011] | [−0.023, 0.012] |
| Total response, real vortex − smooth lens | +2.083 | [2.004, 2.159] | [1.776, 2.390] |

- Frozen verdicts: the angular effect is reproducible, and the arrangement effect is "not attributed".
- By training seed 0 to 4, the arrangement effect was −0.052, −0.008, −0.020, −0.044 and −0.007.
- The sign depends on the intervention: spreading the light evenly gives −0.106 instead of +0.252.
- In 469 of the 1,000 lenses L is below 0.25″, so there is hardly any arrangement to test.

**Phase 4** ([report][P4]): 2,000 lenses, namespace 866, standard host, axion log-odds, and 778 lenses with L ≥ 0.5″.

| Change from the original vortex | Mean (logits) | 95% over lenses | 95% over training seeds |
|---|---:|---|---|
| Rearranged at fixed radii (primary) | +0.027 | [0.017, 0.037] | [0.004, 0.050] |
| Independent angles | +0.022 | [0.012, 0.033] | [−0.001, 0.045] |
| Smeared | +0.042 | [0.032, 0.052] | [0.015, 0.069] |
| Smooth twin | −0.689 | [−0.739, −0.638] | [−0.850, −0.529] |

- Frozen verdict: "small effect", below the 0.1 limit, so the answer was "no". By training seed, the primary effect was 0.028, 0.033, 0.006, 0.054 and 0.013.
- **The robustness requirement was not met:** four of six comparisons agreed. The independent-angle and noiseless ones did not. The size is settled, the sign is not.
- The twin also has a heavier host. The change in radial light predicts 71% of the variation in its effect.

Phases 3 and 4 use different hosts and scores, so their values cannot be compared directly.

**Re-analysis of the Phase 4 scores** ([data][REAN], made afterwards, with one interval over networks and lenses). The sign is now real minus the control. At L ≥ 0.5″, `real − smeared` is −0.042 [−0.068, −0.015], and `real − twin` is +0.689 [0.533, 0.846]. By length:

| L (″) | Lenses | Real − twin | Real − smeared |
|---|---:|---|---|
| 0–0.1 | 517 | +1.743 [1.387, 2.099] | +0.000 [0.000, 0.001] |
| 0.1–0.25 | 420 | +1.724 [1.377, 2.071] | −0.000 [−0.002, 0.001] |
| 0.25–0.5 | 285 | +1.708 [1.357, 2.059] | −0.006 [−0.013, 0.002] |
| 0.5–0.8 | 205 | +1.576 [1.252, 1.901] | −0.012 [−0.027, 0.004] |
| 0.8–1.2 | 173 | +1.046 [0.794, 1.297] | −0.048 [−0.073, −0.022] |
| 1.2–1.8 | 175 | +0.227 [0.113, 0.341] | −0.065 [−0.103, −0.026] |
| 1.8–3.1 | 225 | −0.033 [−0.070, 0.004] | −0.047 [−0.092, −0.003] |

**The length split was chosen after seeing these scores.** Applied to them, Study B's rule gives long −0.033, short +1.735 and a ratio of −0.02. That checks the code and is not evidence. It is the reason for the test on new lenses.

### Known about the other architectures

Only accuracy and training status ([#731 results][R731]), and the spread of their logits on standard images. Their scores on real, smeared and twin images are unknown.

### New in this study, and not yet measured

- `real − smeared` and `real − twin` for ResNet, C4, the hybrid, the 60-epoch CNN and the descriptive arms.
- Whether the length pattern returns on lenses that were not used to find it.
- Every value on namespace 867. For the five known networks, a small `real − smeared` is expected.

### Limits of the earlier phases

One architecture, five training seeds and one simulator. Both freezes were local commits or hashes, so their times are self-attested. Phase 3's published GPU scores were made with TF32 on, and single values differ from the reference by up to 0.009 logits, above the original 0.005 limit. The averages and decisions were not affected.

## 9. Checks and reproducibility

**Before the run counts,** repeated at the commit used for the run:

1. Renders of 20 Phase 4 lenses are bit-identical to the stored ones.
2. The loader reproduces the 35 nominal `benchmark_11cond` confusion matrices of [#731][R731].
3. TF32 is off, and CPU and GPU logits differ by less than 0.005 on 30 images per network.
4. Every checkpoint matches its SHA-256, or it is refused.
5. The scorer refuses trained networks without the URL of the public protocol comment.

The first three passed on 27 December ([renderer][PARITY], [loader][LOADER], [precision][PREC]), on a base of `main` at `2faba7a`. The generator and network code have changed on `main` since then, so the old passes do not count for the run.

**Recorded with the results:** the approval comment, the commit, script hashes, package versions, hardware, failed lenses, raw logits, per-network values and all adjusted and unadjusted p-values. The simulator is the pinned environment of `sandbox/Dockerfile`. Commands are in the reproduction notes of the [first][REPA] and [second][REPB] draft.

**Results go on a new page.** The published Phase 3 and 4 results stay as they are. The run needs no training and takes about 20 minutes.

## 10. Checkpoints

From the releases [`v1.0.0-checkpoints`](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v1.0.0-checkpoints) (`ref_cnn_ep25_mps` and the ridge) and [`v2.0.0-phase4-checkpoints`](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v2.0.0-phase4-checkpoints) (all others). The values are those on `main`, in [`model1_phase4_results`][R731] and [`model1_reference_run`][RREF].

<details><summary>All 35 checkpoints, the ridge and the two archives</summary>

| Arm | Seed | SHA-256 |
|---|---:|---|
| `resnet_small_s4_ep60` | 0 | `8afa616e28505846adb67ff1af47160692c527b2ab50258b631ca1362c03a6b2` |
| `resnet_small_s4_ep60` | 1 | `37ef945aba797919baf8bcd9735944115e7e11caa171c47a441ed90d3f3c4d50` |
| `resnet_small_s4_ep60` | 2 | `1a630f845aeb42e056d06405f164667f6b38a401f90552a8909188967d7b179b` |
| `resnet_small_s4_ep60` | 3 | `e7d5c29478e75c2afbc322f40b6998284ea4f5be9f0f3f724563a1c92af6ae5e` |
| `resnet_small_s4_ep60` | 4 | `2afd3c1a7478391c3cabdc059af0a82ffd064e2427d7c692d968b4b7053e2225` |
| `c4_equiv_matched_ep60` | 0 | `d1c380c125c4c3e033bd82562209f822ba4c0af4b528fc52497f0b1cb3fe4367` |
| `c4_equiv_matched_ep60` | 1 | `8569347614c5a5d88dfa2f70a706c5f8ebe7bbc07b6ff0877ae4a396e459f0fb` |
| `c4_equiv_matched_ep60` | 2 | `afa86ed11f329476e3460f722e186b78e31b71baac24e2a8f83c9fc4050ee9cd` |
| `c4_equiv_matched_ep60` | 3 | `55a81bcad7b090916bacc66e7ec03b9c40eb61659bf5597446ffc443a8482db4` |
| `c4_equiv_matched_ep60` | 4 | `f5f76537097a8fc032cbbb16d24399316c6f654b741d7407bb8f7275a6b7c3d1` |
| `cnn_medium_s4_ep60` | 0 | `7b86755ed2b71cc72e27931c43d43b64da9a2bc5643df1565041a742e1338ec8` |
| `cnn_medium_s4_ep60` | 1 | `98009d464765c15eefca430858a70c5c7ae8b4ff8a6c59196dfa97882c958a38` |
| `cnn_medium_s4_ep60` | 2 | `f9308e3147c3e0774d8fd7c1676866ce9cde40206e2fc5340ec8c7b752fafa40` |
| `cnn_medium_s4_ep60` | 3 | `0a78c60e4aecc9f17044bd319c17f56c82a297cd6837a2a2734c46534ec30065` |
| `cnn_medium_s4_ep60` | 4 | `66083383d62ef45085de3efe0308e1ca6c59e36e2591a8e598af4c52bf3638b6` |
| `ref_cnn_ep25_mps` | 0 | `9cb35eaf127f2665bd2f0ccff67be04c9d5af7d300f9ea6c08b068b9a94e9859` |
| `ref_cnn_ep25_mps` | 1 | `3a593700dabb45f6675037ce45ff6fff787984bcc12231562c8286380afb04e8` |
| `ref_cnn_ep25_mps` | 2 | `65f260f94a5afa2c0c538df0ecdae1126df193eb82fe33430c1bbad0578871d6` |
| `ref_cnn_ep25_mps` | 3 | `1d261182b98d7c53df612e3934deacbfaf02f4c2cf1a3da0dfec406d911a7672` |
| `ref_cnn_ep25_mps` | 4 | `d44311f10af530cad4bf0975f243d2c070622ca22cbc0a6907a446cdac92565e` |
| `hybrid_matched_256_ep60` | 0 | `98cbabc8996d70b7ba5ccf5496afe146052e462d9bb8e1315b82f264b4dc35d0` |
| `hybrid_matched_256_ep60` | 1 | `862de51cae8a41607ce5f28a1ecc7c05b6f12abfb955838f09f6f95b37394af3` |
| `hybrid_matched_256_ep60` | 2 | `2bb2296e7098ccf8421af279f800dfc49d08690e4d4ed07e9acd31080e7b8171` |
| `hybrid_matched_256_ep60` | 3 | `4f735da6d58a5b78fe9e5ae31410470415ad73889e2ae9d30c83e313072bba8d` |
| `hybrid_matched_256_ep60` | 4 | `f23430acc76db79add3288dc5717895e8c78b1f400c8b3091e40e647c859dc02` |
| `cnn_medium_s4_ep25_t4` | 0 | `2f95a051497ef59b84f7f7d3b66fff5451bb280fa7313e3222ccf4fe0c2a6dec` |
| `cnn_medium_s4_ep25_t4` | 1 | `bff1c9bb9750e2050005ac50a55ec3b7b884cbdf042e1a8fef3a128764e1f002` |
| `cnn_medium_s4_ep25_t4` | 2 | `8314a855fb39131d602d700dd7966de645857c2b04b26c96762f366119bd719a` |
| `cnn_medium_s4_ep25_t4` | 3 | `b68389d4be160408988f25b91a43b21ad1c5474ddfc86389368545041fc0f79d` |
| `cnn_medium_s4_ep25_t4` | 4 | `3931d3aee419aa10223c390974c92951a8d8891577fd3edef11d0211211b9a0c` |
| `c4_equiv_small_ep60` | 0 | `12d25c35583804c1bfce9acbe4d3803e0376af53a4e4457e8132b8685a28e180` |
| `c4_equiv_small_ep60` | 1 | `07a45afa351d18caad353a479ab555326a04f635bead52e92702cac6591a65e9` |
| `c4_equiv_small_ep60` | 2 | `dd47ef690d9462fb44e5915fbb9f98597c0f4af04a9bb90ceb708fd449888d93` |
| `c4_equiv_small_ep60` | 3 | `5dd2d6db1aebe2a203efd63255a46b5dc40702ea72074792714e120404d62c7d` |
| `c4_equiv_small_ep60` | 4 | `74a80af4550fedc9428c7502fce60b464d858296c0fd34fef5eb4ea5856e66eb` |
| ridge `radial_baseline.npz` | | `b50a111f1c44541b6dd576f030d9229e158b8b91ed53b0320e199f9c8af8a99b` |
| archive `shift360_model1_checkpoints_v1.tar.gz` | | `cc42ac2b613125c6dc1f5f7c57b737bd1e5d1c3f21faae17dbc90565ed74c6a4` |
| archive `phase4_731_model1_checkpoints_v2.tar.gz` | | `d0903a63fd3f06fd5a430cd103a2429e519b1d3455c31bcd153b0152dce39013` |

</details>

## 11. Where each choice comes from

| Choice | Source |
|---|---|
| `real − smeared` as the one primary contrast for architectures | Maintainer, [26 December][M2] |
| L ≥ 0.5″, 0.1 logits | Phase 4 protocol |
| One interval over lenses and networks, SHA-256, TF32 off, new lenses that avoid `[731, 1]` | Maintainer, [26 December][M1] |
| Holm over ResNet and C4, failed arms stay in, 15% limit | [Cross-architecture draft][A], accepted on [28 December][M3] |
| CNN as reference, hybrid as exploratory | the same draft, confirmed on [31 December][M4] |
| Gate, verdict table, answer rule, seeds, 1,200 lenses, 5% stop | the same draft ("as written", 28 December; "as in your current draft", 31 December) |
| Length test as a second primary question with its own rule, on the images of Study A | Maintainer, [28 December][M3] |
| Its groups, gate, 15% limit and test | [Smooth-twin draft][B], where it was a planned secondary test |
| `real − smeared` beside both, matched control left out | Maintainer, [28][M3] and [31 December][M4] |

## 12. Open points

For the maintainer:

1. **No correction across the two primary questions.** Neither draft nor the discussion sets one. This protocol gives each question its own 5% level and reports both. Is that right?
2. **The details of the length rule.** The groups (L < 0.25″ and L ≥ 1.8″) and the test with 4 degrees of freedom come from the draft, but were not discussed one by one. Are they fine as the rule of a primary question?
3. **Should "not confirmed" be split?** The current rule does not separate a long response shown to exceed the 15% limit from a result that is too uncertain. May we also test the same limit in the opposite direction, with the same 5% level, standard error and 4 degrees of freedom? "Not confirmed" would then mean that the limit is exceeded, and the remaining cases would be "inconclusive". "Confirmed" and "not assessable" would stay as they are. This is a proposal only: unless you approve it, the rule in section 6 applies unchanged.

Not methodological, but needed before the run:

4. The scripts are on two branches and must be brought together. The length analysis prints only `real − twin` so far. The `real − smeared` and ridge values per length group must be added and tested on untrained networks, and its verdict text, which still says "vanishes", must match section 6.
5. The checks of section 9 must be repeated on current `main`.

## 13. Limits of this study

- Five training seeds per arm, one training set and one simulator. The number of networks limits the precision more than the number of lenses.
- ResNet and C4 had the same number of epochs, but not an equal fit: about 90–91% against almost 100% training accuracy.
- In simulation, networks that behave exactly like the Phase 4 ones on their own logit scale would meet the absolute limit alone in only about 26% (ResNet) and 4% (C4) of studies. This is why the relative limit is there.
- If other architectures vary more between seeds than the CNN does, "inconclusive" becomes more likely.
- Seeds are disjoint from the training seeds, but the images themselves were not compared.
- Nothing here is about real observations or the nature of dark matter.

[A]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/0c67ea1120868fbf0b4cb6d5dd0bf9eb3293d7f0/research/cross_architecture/PROTOCOL.md
[B]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/49887d7ca309cfe354e65045c7608f3a0f5a2b9d/research/smooth_twin/PROTOCOL.md
[SEEDS]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/0c67ea1120868fbf0b4cb6d5dd0bf9eb3293d7f0/research/cross_architecture/results/seed_check.json
[CROSSED]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/0c67ea1120868fbf0b4cb6d5dd0bf9eb3293d7f0/research/cross_architecture/analysis/crossed.py
[SCALE]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/0c67ea1120868fbf0b4cb6d5dd0bf9eb3293d7f0/research/cross_architecture/results/blind_scale.json
[PARITY]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/0c67ea1120868fbf0b4cb6d5dd0bf9eb3293d7f0/research/cross_architecture/results/render_parity.json
[LOADER]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/0c67ea1120868fbf0b4cb6d5dd0bf9eb3293d7f0/research/cross_architecture/results/loader_validation_gpu.json
[PREC]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/0c67ea1120868fbf0b4cb6d5dd0bf9eb3293d7f0/research/cross_architecture/results/precision.json
[REPA]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/0c67ea1120868fbf0b4cb6d5dd0bf9eb3293d7f0/research/cross_architecture/REPRODUCE.md
[REPB]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/49887d7ca309cfe354e65045c7608f3a0f5a2b9d/research/smooth_twin/REPRODUCE.md
[LENGTH]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/49887d7ca309cfe354e65045c7608f3a0f5a2b9d/research/smooth_twin/analysis/analyse.py
[REAN]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/49887d7ca309cfe354e65045c7608f3a0f5a2b9d/research/smooth_twin/results/reanalysis.json
[P3]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/e443c90e3f3c6cefa1ffd79de5875e24806ba0b7/docs/model1_phase3_angular_response/README.md
[P4]: https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/fee9a611f59b9839c9dec90273658a60bc55fe24/issue-865-research-submission/phase4_spatial_coherence/REPORT.md
[R731]: https://github.com/ML4SCI/DeepLense-AI-Scientist/blob/a23a3243d0016e86f749d4acdd31c7f825c86ae0/docs/model1_phase4_results/README.md
[RREF]: https://github.com/ML4SCI/DeepLense-AI-Scientist/blob/a23a3243d0016e86f749d4acdd31c7f825c86ae0/docs/model1_reference_run/README.md
[M1]: https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865#issuecomment-8084267567
[M2]: https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865#issuecomment-8101599264
[M3]: https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865#issuecomment-8137352926
[M4]: https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865#issuecomment-8263215478
