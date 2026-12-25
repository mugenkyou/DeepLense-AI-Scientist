# Protocol: what does the saliency evaluation measure? (#865)

Written before any CNN attribution was computed on the benchmark images. The scripts were
debugged on the generator's development groups (`--smoke`, namespace `[360, 1]`).
`protocol.sha256` holds this file's hash. Later changes go in the report, not here.

## Known beforehand

- `ring_matched` accuracy and recall in `docs/model1_reference_run/metrics.json`
  (mean accuracy 0.346; cdm recall 0.178, axion recall 0.028).
- An earlier local analysis put the AUC of the #360 CNNs for ring-matched cdm against
  no_sub near 0.50. So a weak local-structure effect at ring_matched is expected, and the
  counterfactual test there is a confirmation, not a discovery.
- `ig_over_input` for the #426 checkpoints (`docs/model1_measured_run/`).
- Not known: footprint attribution, the ring/local split of nominal predictions,
  scrambling, deletion, D4 and seed agreement for these checkpoints.

## Fixed choices

- **Images:** the #360 benchmark, namespace `[360, 2]`, `nominal` and `ring_matched`.
  Prediction tests use groups 0-99. Attribution tests use 27 groups chosen by ID: every
  multiple of 4 from 0 to 96, plus 50 and 99. D4 uses groups 0, 20, 40, 50, 60, 80, 99.
- **Models:** the five #360 `cnn_medium_s4` checkpoints; the same architecture with
  randomised weights (seed from each checkpoint's SHA-256, as `run_saliency.py`); the
  ridge `radial_baseline.npz`; and an angular-only matched filter as positive control.
- **Attribution:** `dlens.tools._saliency.integrated_gradients`, 256 steps, blank
  (zero-count) baseline. Targets: the substructure class logit `z_c`, and the contrast
  `z_c - z_no_sub`. The contrast is primary, because one softmax logit alone has no
  fixed meaning.
- **Footprint:** `S` is the noiseless count difference between the substructure image
  and its smooth twin over the pixel noise. The primary mask is the fewest pixels holding
  50% of `sum(S^2)`; sensitivity masks hold 80%, or are the top 5% of `|S|`.
  Primary signal: `ring_matched - no_sub`. Secondary: `nominal - smooth twin`.
- **Exclusions:** a pair with total S/N `sqrt(sum(S^2)) < 5` or fewer than 5 mask pixels.
  Undefined ratios are counted and reported. Nothing is excluded for what a model does.
- **Primary metric:** `radial_enrichment`, the |IG| in the mask over what the map's own
  1-pixel radial profile and the input predict there. It is 1 for any radial-only model.
  Plain `enrichment` (attribution share over input share) is also reported.
- **Primary comparison:** the paired difference in `radial_enrichment` between the
  ring_matched cdm image and its no_sub partner (`sham`: same mask, same target), averaged
  over the five seeds. axion is secondary.
- **Counterfactuals:** margin `m = z_c - z_no_sub`. Ring effect `m(twin) - m(no_sub)`,
  local effect `m(nominal) - m(twin)`, ring-matched local effect
  `m(ring_matched) - m(no_sub)`. Four noise draws, averaged within a group.
- **Scrambling:** pixels shuffled in 1-pixel radial bins. no_sub is scrambled too, to
  show how far the operation itself moves predictions.
- **Deletion/insertion:** true-class probability, zero-count replacement, 20 equal steps
  over the non-zero pixels, trapezoid area. Controls: random (3 orders), raw brightness,
  ridge IG, randomised-CNN |IG|. Brightness is the control that matters most.
- **Statistics:** group bootstrap (2,000 resamples, seed 0) of the seed-averaged value,
  and a separate Student-t interval over the five seeds. The two are never merged. No
  p-values. Per-seed values are always given.

## How results will be read

- Attribution finds the substructure if the primary difference is above 0 with both
  intervals excluding 0, and `radial_enrichment` is above that of the randomised models.
- Predictions depend on local substructure if the local effect's intervals exclude 0.
  Its size is compared with the ring effect.
- `ig_over_input` could serve as a substructure measure only if it separates models that
  use substructure from models that cannot. The ridge baseline cannot; the angular
  template uses nothing else.
