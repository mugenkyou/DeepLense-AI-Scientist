# Model I Phase 3: do the CNNs respond to the angular arrangement of axion substructure?

Phase 3 of the investigation in [#865](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865).
Five trained `cnn_medium_s4` checkpoints were scored on 1,000 new simulated lenses. Scored on 2026-12-25.

**Result.** When the light change caused by an axion vortex is spread around each ring *along the smooth
lens's light*, the CNNs' axion margin drops by **0.252 logits**. This angular part is about 12% of the total
response of 2.083 logits. A control vortex smeared into circles, which has no angular arrangement, gives
**0.279**. The difference, **−0.026**, is **not attributed** to the arrangement of the substructure under the
rule frozen before scoring.

The size, and even the sign, depend on the intervention: spreading the same light *evenly* around each ring
gives −0.106 instead of +0.252.

## Research question

Do these CNNs respond to how axion substructure is arranged in angle, separately from how it moves light in
radius?

The saliency score `ig_over_input` from [#492](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/492)
cannot answer this. It sums attribution over a whole ring, so it shows at which *radius* a model looks, not what
it responds to *along* the ring. In principle, a model that sees only the mean brightness of each ring can also score
above 1. The project's real radial baseline does not: it scores about 0.27–0.30 at ±0.25″.

| Phase | What it did |
|---|---|
| 1 | Examined `ig_over_input`, which measures radius by definition, and scored the real radial baseline with it |
| 2 | Found an angular effect of 0.185 logits on the 100 benchmark lenses |
| **3 (this page)** | Tests that effect on 1,000 new lenses and adds the smeared control |

Phases 1 and 2, the figures and the raw scores stay in the
[full research package](https://github.com/mugenkyou/DeepLense-AI-Scientist/tree/7b6370852379bc9e0ec9b8a54365d53adac7e54d/issue-865-research-submission).

## Method

**Lenses.** Seeds `SeedSequence([360, 865, group])`, groups 0 to 999, chosen by number only. All 1,000 rendered.

**Models.** The five [#360](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/360) checkpoints (seeds 0–4),
and the radial ridge baseline, which sees only the mean of each 3-pixel ring.

**Three lenses per group.** Source, shear, host shape, host centre and exposure are the same in all three.

| Lens | Substructure | Host mass |
|---|---|---|
| Smooth | none | nominal |
| Real vortex | the simulator's 100 equal point masses on a line through the centre | lowered so the Einstein radius matches the smooth lens |
| Smeared vortex | each point spread evenly around its own circle about the centre | same as the real vortex |

**Score.** The margin is `z_axion − z_no_sub`. Every value below is a change in margin, in logits.

**Interventions.** Let *T* be the observed counts of the smooth lens and *D* the noiseless light difference
between a vortex lens and the smooth lens. Each intervention keeps the total of *D* in every ring and changes
only where it sits along the ring.

| Name | What replaces *D* |
|---|---|
| Smooth-light spreading (**primary**) | *D* spread around each 1-pixel ring in proportion to the smooth lens's light |
| Uniform spreading | *D* spread evenly over each 1-pixel ring |
| 3-pixel rings | as the primary, with wider rings |

**Contrasts.**

| Name in the files | Definition | Role |
|---|---|---|
| `angular` | margin with the real vortex's *D*, minus margin with that *D* spread | primary |
| `angular_smeared` | the same for the smeared vortex | control |
| `arrangement` | `angular` − `angular_smeared` | key secondary |
| `axion_minus_smeared` | real vortex directly against smeared vortex, no spreading | secondary |
| `full` | margin with the real vortex's *D*, minus margin of the smooth lens | total response |

**Why the smeared control.** An angular effect alone does not show a response to the substructure's arrangement:
the lensed arcs are not symmetric, so even a perfectly circular change in mass changes the light unevenly along the
ring. The smeared vortex keeps the mass inside every radius and has no angular arrangement. Its limit: it removes
**two** things at once, the line the points lie on and the points themselves.

**Uncertainty.** The four noise draws of a lens are averaged first, so the lens is the unit.

- *Group interval:* 95% bootstrap over lenses, models fixed (2,000 resamples).
- *Seed interval:* 95% Student-t over the five training seeds, lenses fixed.
- *Joint interval:* covers both together. It was added after the experiment and decides nothing.

**Frozen decision rules** ([`PROTOCOL.md`](issue_865_phase3/PROTOCOL.md)).

- *Primary:* **reproducible** if the group and seed intervals both lie above 0 and the ridge effect is below 1e-6.
- *Arrangement:* **attributed** if both intervals lie above 0; **not attributed** if both upper limits are below
  0.093; otherwise unresolved. The limit 0.093 is half of the Phase 2 effect.

## Results

### Frozen analysis, 1,000 lenses

| Contrast | Mean | Group interval | Seed interval | Ridge baseline, mean |
|---|---:|---|---|---:|
| **`angular`, smooth-light spreading (primary)** | **+0.252** | [0.209, 0.295] | [0.172, 0.333] | 0 by construction |
| `angular_smeared`, smooth-light spreading | +0.279 | [0.262, 0.295] | [0.213, 0.344] | 0 by construction |
| **`arrangement` (key secondary)** | **−0.026** | [−0.067, 0.013] | [−0.052, −0.000] | 0 by construction |
| `axion_minus_smeared` (secondary) | −0.006 | [−0.021, 0.011] | [−0.023, 0.012] | +0.001 (0.112 rms per lens) |
| `full` (total response) | +2.083 | [2.004, 2.159] | [1.776, 2.390] | +0.366 |

**Verdicts:** primary **reproducible**; arrangement **not attributed**, because both upper limits (0.013 and −0.000)
are below 0.093.

Joint intervals: `angular` [0.17, 0.33], `arrangement` [−0.07, 0.02].

| Seed | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| `angular` | +0.218 | +0.364 | +0.230 | +0.202 | +0.248 |
| `angular_smeared` | +0.270 | +0.372 | +0.250 | +0.247 | +0.254 |
| `arrangement` | −0.052 | −0.008 | −0.020 | −0.044 | −0.007 |

### Planned secondary summaries: spread over lenses

| Contrast | Median | 10% trimmed mean | Lenses above 0 | Shared size |
|---|---:|---:|---:|---|
| `angular` | +0.262 | +0.315 | 82% | 0.72 [0.67, 0.77] |
| `angular_smeared` | +0.201 | +0.242 | 94% | 0.38 [0.36, 0.40] |
| `arrangement` | +0.001 | +0.021 | 52% | 0.63 [0.57, 0.69] |
| `axion_minus_smeared` | −0.001 | −0.016 | 46% | 0.21 [0.19, 0.23] |

*Shared size* is the typical size per lens regardless of sign, counting only what the five seeds agree on, with its group
interval. The mean `arrangement` effect is pulled down by a tail of strongly negative lenses: its median is about 0 and
its trimmed mean is slightly positive. None of these change the frozen verdict.

### Planned secondary split: vortex length

| Vortex half-length | Lenses | `angular` | `angular_smeared` | `arrangement` |
|---|---:|---|---|---|
| Inside the Einstein ring | 835 | +0.292 [0.251, 0.331] {0.207, 0.376} | +0.324 [0.306, 0.343] {0.256, 0.392} | −0.032 [−0.067, 0.000] {−0.059, −0.006} |
| Reaching beyond it | 165 | +0.053 [−0.119, 0.223] {−0.014, 0.120} | +0.048 [0.035, 0.062] {−0.008, 0.105} | +0.005 [−0.171, 0.177] {−0.028, 0.038} |

Square brackets: group interval. Curly brackets: seed interval. The angular effect is established for vortices inside
the ring, not for those reaching beyond it.

### Planned sensitivity checks

These ask how much the answer moves when a choice changes. They reuse the same lenses and models, so they are **not**
independent confirmations.

| Version | `angular` | `arrangement` |
|---|---|---|
| Primary | +0.252 [0.209, 0.295] {0.172, 0.333} | −0.026 [−0.067, 0.013] {−0.052, −0.000} |
| **Uniform spreading** | **−0.106 [−0.197, −0.011] {−0.222, 0.010}** | not run |
| 3-pixel rings | +0.320 [0.276, 0.362] {0.238, 0.401} | not run |
| Newly drawn counts | +0.177 [0.142, 0.211] {0.099, 0.255} | −0.017 [−0.051, 0.017] {−0.043, 0.010} |
| No noise | +0.115 [0.093, 0.136] {0.023, 0.208} | −0.014 [−0.032, 0.004] {−0.028, −0.000} |
| 3× supersampled, lenses 0–199 | +0.306 [0.209, 0.396] {0.165, 0.447} | +0.046 [−0.039, 0.127] {−0.054, 0.146} |
| Standard rendering, same 200 lenses | +0.306 [0.208, 0.398] {0.166, 0.446} | +0.046 [−0.041, 0.129] {−0.054, 0.146} |

`summary.json` says `robust: true`. The frozen rule behind it covers only the two noise versions, not the choice of
intervention, which changes the sign.

### Exploratory: long vortices only

> **Post hoc.** A maintainer looked at this subset in the #865 review, after the results were known. It is a hint
> for the next design, not a result.

In 469 of the 1,000 lenses the half-length is below 0.25″ (5 pixels), so there is hardly any arrangement to remove.
For the 382 lenses with a half-length of at least 0.5″:

| Contrast | Mean | Joint interval | Ridge baseline, rms per lens |
|---|---:|---|---:|
| `arrangement` | −0.071 | [−0.184, 0.041] | 0 by construction |
| `axion_minus_smeared` | −0.004 | [−0.052, 0.044] | 0.176 |

Over all 1,000 lenses the ridge's rms on `axion_minus_smeared` is 0.112. The direct contrast is therefore not free of
radial light changes.

## Interpretation

**Supported**

- The CNNs respond to angular features of the lens light, as defined by smooth-light spreading. The effect
  reproduced on new lenses and in all five seeds.
- The effect does not need the substructure's arrangement: the smeared vortex gives as much.
- An average push towards axion of 0.093 logits or more from the arrangement is excluded by the frozen rule.
- About 88% of the total response (1.830 of 2.083 logits) remains after smooth-light spreading. This is a description of
  the measured split, not evidence that the networks learned dark-matter physics.

**Not supported**

- That the CNNs ignore the arrangement. Single lenses scatter widely (standard deviation 0.66 for `arrangement`), and
  most of that scatter comes from the artificial spread images: the correlation is −0.92.
- That the angular effect has one definite size or sign. It belongs to the named intervention.
- Anything about other architectures or real observations.

**Why the radial baseline matters.** Spreading keeps every ring total, so a radial-only model must give exactly 0. That
validates the calculation; it says nothing about the CNNs. On the direct contrast the baseline is not zero for single
lenses, which is why it stays in the tables.

## Reproduce

Run from the repository root, in a POSIX shell such as bash.

| Needed for | Environment |
|---|---|
| Checking results, tests | `uv sync` |
| Scoring | the same; `--device cuda` also needs an NVIDIA GPU and a CUDA build of PyTorch (on Windows the default build is CPU-only). `--device cpu` works, but is slower |
| Rendering | the simulator image built from [`sandbox/Dockerfile`](../../sandbox/Dockerfile) |

```bash
D=docs/model1_phase3_angular_response
S=$D/issue_865_phase3/scripts
```

**1. Check the frozen files and the tables on this page.** No GPU, checkpoint or simulator is needed.

```bash
(cd $D && sha256sum -c issue_865_phase3/protocol.sha256)
uv run pytest $D/issue_865_phase3/tests

# Raw scores: every lens, seed and noise draw (3 MB, kept outside this repository)
curl -fL -o effects.csv https://raw.githubusercontent.com/mugenkyou/DeepLense-AI-Scientist/7b6370852379bc9e0ec9b8a54365d53adac7e54d/issue-865-research-submission/results/phase3/effects.csv
uv run python $D/check_results.py effects.csv
```

`check_results.py` checks the file's hash, recomputes the means and seed intervals with separate code, and prints the
joint intervals, the exploratory table and the ridge values.

**2. Render.** `WORK` is a new folder outside the repository (about 1 GB).

```bash
WORK=$HOME/phase3-work; mkdir -p $WORK
docker build -t dlens-sim sandbox
sim() { docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=scripts \
          -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/repo:ro" -v "$WORK:/work" -w /repo dlens-sim "$@"; }
sim python $S/render_groups.py /work/renders --namespace 865 --groups 1000
sim python $S/render_groups.py /work/renders_ss3 --namespace 865 --groups 200 --supersampling 3
sim python $S/check_renders.py /work/renders /work/check_renders.json
```

**3. Score.** `CKPT` is the folder with the five `.pt` files and `radial_baseline.npz`. Each file's hash is checked on
loading.

```bash
for i in 0 1 2; do
  uv run python $S/angular_effect.py --renders $WORK/renders --checkpoints $CKPT --out $WORK/parts --device cuda --part $i/3
done
uv run python $S/angular_effect.py --renders $WORK/renders_ss3 --checkpoints $CKPT --out $WORK/parts_ss3 --device cuda
```

**4. Analyse, then compare with `results/`.**

```bash
uv run python $S/summarize_phase3.py --renders $WORK/renders --parts $WORK/parts --parts-ss3 $WORK/parts_ss3 --out $WORK/results
for s in 0 1 2 3 4; do uv run python $S/cpu_check.py --renders $WORK/renders --checkpoints $CKPT --out $WORK/cpu --seed $s; done
uv run python $S/post_checks.py --renders $WORK/renders --checkpoints $CKPT --out $WORK/results   # needs a GPU
```

Step 4 writes `summary.json`, `effects.csv`, `groups.csv`, `per_group.csv`, `per_seed.csv` and `post_checks.json` to
`$WORK/results`. Scores can differ by about 0.01 logits per value on other hardware (see TF32 below).
The rows of `effects.csv` follow the number of `--part` pieces: with 3, as here, the order is the original one.

### Files here

| Path | Contents |
|---|---|
| `issue_865_phase3/` | Frozen protocol, its hashes, the Phase 3 scripts and their tests |
| `issue_865_phase2/`, `scripts/issue_865/` | The four earlier modules that the frozen scripts import |
| `results/` | `summary.json` (all statistics), `per_seed.csv`, `per_group.csv`, `groups.csv` (lens parameters), and the outputs of the checks |
| `precision_verification/` | Supplementary precision checks, made after the experiment; **not** Phase 3 results |
| `check_results.py` | Written for this page after the experiment; not frozen |

The folder names look unusual on purpose. The frozen scripts find each other by these paths, so moving them would mean
editing files whose hashes were recorded before scoring.

## Verification

| Check | Result | Source |
|---|---|---|
| Renderer against the 100 old benchmark lenses, as regenerated locally (see Provenance) | Bit-identical, 110 comparisons | `verification.json` |
| Failed renders | 0 of 1,000 | `verification.json` |
| Einstein radius, real vortex against smooth lens | Within 1e-15″ | `verification.json` |
| Ring totals kept by the primary intervention | Within 3e-12 counts | `verification.json` |
| Smeared lens against 720 real points per circle, 3 lenses | Within 0.0001%, 0.6% and 3% of the smeared lens's light difference | `check_renders.json` |
| Seeds shared with namespaces 1–3 or the training seeds | 0 of 4,000 | `check_renders.json` |
| Images or lenses also in the locally regenerated old benchmark | None | `verification.json` |
| CPU scores against separate float64 code, 4 lenses per seed | Within 0.000007 logits | `verification.json` |
| Headline numbers with separate code | Agree | `check_results.py` |
| Tests | 15 passed | `issue_865_phase3/tests` |

The tests cover the ring totals of each intervention, the zero effect for a radial model, the averaging of noise draws and
the decision rules. They do not cover rendering or the checkpoints, and the default `pytest` run does not collect them.

A maintainer also recomputed the headline means from `effects.csv` and confirmed that the published protocol and scripts
match the frozen hashes
([#865](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/865)).

`verification.json` was written by `verify_phase3.py`. That script needs the Phase 1 and 2 files and renders, so it stays
in the [research package](https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/7b6370852379bc9e0ec9b8a54365d53adac7e54d/issue-865-research-submission/scripts/phase3/verify_phase3.py).

### GPU precision and TF32

**The published single-image scores do not meet the original 0.005-logit limit.** Three sets of scores appear below:

| Set | TF32 | Status | Meets 0.005 for every value checked? |
|---|---|---|---|
| **Published scores**, 2026-12-25 | on | The only confirmatory results: `results/` and `effects.csv` | **No** |
| Same-machine reproduction, 2026-12-26 | on | Repeats the published values exactly, error included | **No** |
| TF32-off sensitivity check, 2026-12-26 | off | Supplementary; replaces nothing | Yes |

- **Original check, failed.** GPU scores had to agree with float64 to 0.005 logits per value. They did not. One of the
  four noise draws was also scored on the CPU for all lenses and seeds: 376 of those 20,000 values (1.9%) differ by 0.005
  or more, up to 0.009. This check still fails for the published scores.
- **Replacement, added after that failure.** The CPU must agree with float64 (it does, to 0.000007), and the averages
  must agree between GPU and CPU to 0.002. The largest shift in any seed's average is 0.00014 logits.
- **Cause.** TF32, a reduced-precision mode PyTorch uses for GPU convolutions by default. On a fixed sample of 20 lenses,
  turning it off cuts the largest gap to float64 from 0.007 to 0.000007 logits. Batch size, deterministic mode and
  TF32 for matrix products do not explain the gap, and repeated runs are identical.
- **Rescored with TF32 off.** All 1,000 lenses were scored again as a separate check. None of the 20,000 values then differs
  from the CPU by 0.005 or more (largest gap 0.00002). No mean, seed value or interval on this page moves by more than
  0.0003 logits, no median by more than 0.0008, and all frozen decisions are the same. Single published scores differ
  from this run by up to 0.011.

The two supplementary files are in `precision_verification/`:

- [`precision.json`](precision_verification/precision.json): 14 CPU and GPU settings and the published scores against
  float64, on the 20-lens sample. `gpu_original` is a new run with the original settings; `published_scores` are the
  published values.
- [`scores_tf32_off.json`](precision_verification/scores_tf32_off.json): the 1,000-lens TF32-off check. It holds
  comparison statistics, not raw scores. `original` means published, `new` means TF32 off.

The published scores were made with TF32 on and keep their single-image error; only averages and decisions are shown to
be unaffected. For new runs, set `torch.backends.cudnn.allow_tf32 = False`.

### What was rerun for this page

On the original machine, with the code in this folder on `main` at `67ceeca`:

| Step | Outcome |
|---|---|
| Rendering, all 1,000 lenses and the 200 supersampled ones, image built from `sandbox/Dockerfile` | Bit-identical |
| GPU scoring of the original renders, all lenses, seeds and draws, original settings, plus the ridge | All values in `effects.csv` identical (stored with 6 significant digits) |
| Analysis of the new scores | `summary.json` and the three tables byte-identical |
| CPU scoring, lenses 0–19, seed 0 | Identical |
| `check_renders.py`, `post_checks.py` on the original renders | Identical |

This shows that the numbers follow from the published code, seeds and checkpoints. It is **not** an independent
replication: it used the same machine, GPU and PyTorch version, and it adds no new evidence about the effect.

Not in this folder, but available on request: the raw scores of both reruns, the scripts that wrote the two precision
files, and the counts behind the 376 values and the median comparison above.

## Provenance

| Item | SHA-256 |
|---|---|
| `PROTOCOL.md` | `4bd5cb8767620e36142e3aaf6e116d1c830b9faac867b6a188219ab846282798` |
| `render_groups.py` | `043223a8e6a1275d2c810628e15e427367c7c9406d73924d5ad8b277044db560` |
| `angular_effect.py` | `3c26c6bf4139733a4d0ab2f15216282580f08964d45d005bea69f59aa8ba2177` |
| `summarize_phase3.py` | `6a4c56d7d133181987a8109ccaf235f6902e68e783ef460d438c2fa00acfe2f7` |
| `precision_verification/precision.json` (supplementary) | `9073d67d309395d0420a47cf3f70c7350474854def3aa3f77f2733406401b1e6` |
| `precision_verification/scores_tf32_off.json` (supplementary) | `b05a96bc643817818b728a1c4b8f46530ee13b68959e134bff7cd4c69017e281` |
| `effects.csv` (external) | `5c1590f1888655935a474b56889c1e1849474e622dedbdf76deda49ce406e0a8` |
| `shift360_model1_checkpoints_v1.tar.gz` (external) | `cc42ac2b613125c6dc1f5f7c57b737bd1e5d1c3f21faae17dbc90565ed74c6a4` |

- **Checkpoints** come from the
  [`v1.0.0-checkpoints` release](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v1.0.0-checkpoints).
  The hash of each file is in [`model1_reference_run`](../model1_reference_run/README.md) and in
  `scripts/issue_865/models.py`. They are not included here: that repository states no licence, so ask its owner
  before redistributing them.
- **Source commit** of the original run: `2bbc922db62ef6f2b1600de78f9bcb9c1ae151e0`.
- **Simulator:** Python 3.10.22, lenstronomy 1.9.2, NumPy 1.26.4, SciPy 1.13.1, Astropy 5.3.4, colossus 1.4.2, pyHalo
  `64582dbd`, DeepLenseSim `a0c01910`. The original image used the version pins of `sandbox/Dockerfile` but another
  Python 3.10 base image. An image built from `sandbox/Dockerfile` itself gives the same renders (see above).
- **Scoring:** Python 3.12.16, PyTorch 2.10.0+cu128, NumPy 2.4.6, NVIDIA RTX 3050 Ti Laptop GPU.
- **Hashes of the renders** are in the
  [original manifest](https://github.com/mugenkyou/DeepLense-AI-Scientist/blob/7b6370852379bc9e0ec9b8a54365d53adac7e54d/issue-865-research-submission/provenance/phase3/SHA256SUMS).
  The renders themselves (0.8 GB) are not published, but can be regenerated.
- **Old benchmark manifest: not matched.** The locally regenerated 100-lens benchmark has manifest SHA-256
  `208d9266…ce0a8`; the published one is `a36f0932…82befe`. The manifest records the generating commit, so a difference
  is expected, but the two image lists were not compared.
- **Lost log.** The log of the first, failed verification run (see TF32 above) was overwritten by the final one.

## Limitations

- **One architecture**, `cnn_medium_s4`, and **five training seeds**.
- **Simulated lenses** from one generator, with the Einstein radius matched between classes.
- **The effect depends on the intervention.** Smooth-light and uniform spreading give opposite signs.
- **The smeared control removes the line and the points together.** The same points at random angles would separate them.
- **Few lenses can test the arrangement.** Almost half have a vortex shorter than 5 pixels.
- **The primary images are partly artificial.** Noiseless light is added to noisy counts. With newly drawn counts the
  angular effect is smaller, 0.177.
- **The freeze is self-attested.** The protocol was hashed before scoring, but not posted publicly at the time.
- **Training images were not compared with the new lenses.** Their three documented generator seeds are not among the
  new lenses' seeds, and the images can be rebuilt from
  [`model1_distribution_shift.md`](../model1_distribution_shift.md).
- **GPU single-image precision** is unresolved for the published scores: they do not meet the 0.005 limit. The TF32-off
  check explains the error but does not correct them.
