# Protocol: does the axion angular response replicate on unseen lenses? (#865 Phase 3)

Frozen before any CNN was run on the new groups. `protocol.sha256` holds the hash of this file
and of the scoring and summary scripts. The hash is self-attested, since nothing is committed.
Later changes go in the report, not here.

## Known beforehand

Everything in Phases 1 and 2, plus the following, all from the **old** groups (`[360, 2]`, 0-99):

- Phase 2 ring-matched axion angular effect: 0.185, group interval [0.013, 0.345], seed
  interval [0.096, 0.274]. Phase 2 ran this test on all 100 benchmark groups, not only on the 27
  used for maps, so no benchmark group is unseen.
- That effect has a long negative tail (lowest group -3.17). Mean 0.185, median 0.251, 82% of
  groups positive, group SD 0.846.
- It is largest and steadiest for *short* vortices. The simulated vortex is a line of 100 points
  through the lens centre with half-length 0.03 to 2.9 arcsec. A short one is nearly a central
  point mass and has no angular arrangement. So the endpoint can be non-zero without any.
- The control below, on the old groups: a lens whose vortex is smeared into circles has an
  angular effect of 0.268 [0.215, 0.321] {0.204, 0.332}, **more** than the real vortex.
  Arrangement effect: -0.083 [-0.240, 0.067] {-0.134, -0.031}. The new groups test this.
- With newly drawn counts the old effect is 0.114 [-0.025, 0.241]; without noise 0.090
  [0.012, 0.164]; spread evenly instead of along the arcs -0.181 [-0.542, 0.169]. The value
  depends on what "angular structure removed" means.
- Randomised CNNs respond to nothing here (about 1e-7 logits), and the ridge's zero follows
  from the construction. Both validate the calculation. Neither is evidence about the CNNs.

## New groups

- `gen.seeds(group, 865)`, that is `SeedSequence([360, 865, group])`, groups **0 to 999**, all of
  them. Chosen by number only. `[360, 1]` and `[360, 2]` are used; `[360, 3]` is left alone
  because #731 plans a fresh confirmatory namespace.
- No seed is shared with namespaces 1 to 3 or with the training seeds. Realised lens parameters
  and image hashes are also compared with the old groups.
- **Size.** With SD 0.846, 1,000 groups give a standard error of 0.027 and more than 90% power
  for 0.093, half the Phase 2 effect. Phase 2 had 0.085. One run, no interim look, no extension,
  and no pooling with Phase 2.
- **Other noise draws of a group are not new groups.** The four draws are averaged first.

## Construction

- **Pair.** `no_sub` against `axion` with the host mass multiplied by `gen.match_factor`, as in the
  benchmark's `ring_matched` condition: same source, shear, host shape, exposure and noise streams.
- **Intervention.** T = observed no_sub counts, D = exposure x (axion - no_sub), noiseless.
  R(D) = Phase 2's `ring_spread`: each 1-pixel ring keeps its total of D, spread in proportion
  to the no_sub light.
- **Margin.** `m = z_axion - z_no_sub`, positive towards axion.
- **Endpoint.** `angular = [m(T + D) - m(T)] - [m(T + R(D)) - m(T)]`, unchanged from Phase 2.
- **Models.** The five #360 checkpoints, whose SHA-256 are checked on loading
  (`scripts/issue_865/models.py`), and the ridge as radial-only control:
  seed0 `9cb35eaf...e9859`, seed1 `3a593700...b04e8`, seed2 `65f260f9...871d6`,
  seed3 `1d261182...a7672`, seed4 `d44311f1...2565e`, ridge `b50a111f...8a99b`.
- **Smeared control.** The same host, with each vortex point spread evenly around its own circle
  about the lens centre. The mass inside every radius is unchanged and the ring stays matched.
  Only the angular arrangement of the substructure is gone.

## Endpoints

1. **Primary:** the mean angular effect over groups, draws and seeds.
2. **Key secondary:** `arrangement = angular(axion) - angular(smeared)`.
3. Secondary, never promoted: median, 10% trimmed mean, share of positive groups; vortex
   half-length below or above the ring radius; `m(axion) - m(smeared)` directly; the size of the
   arrangement response regardless of sign, as the root of its mean product over pairs of seeds.
4. **Sensitivity:** 3-pixel rings; even spreading; newly drawn counts (`_sim`); no noise (`_clean`);
   3x supersampled rendering for groups 0 to 199.

## Statistics

As Phase 2: a 2,000-sample group bootstrap (seed 0) of the seed-averaged value, and a Student-t
interval over five seeds. Never merged. No p-values. Per-seed values always given.

## Exclusions

None planned. A group that cannot be rendered (non-finite, failed ring match, ambiguous
aperture) is listed with its reason and not replaced. More than 5% of these stops the study.
Non-finite logits stop the run. No group is dropped for its result.

## Decision rules, in this order

**Primary.**
- **A, reproducible:** both 95% intervals above 0, and the ridge effect below 1e-6 in every group.
- **B, not reproduced:** not A, and the upper limits of both intervals are below 0.093.
- **C, inconclusive:** anything else.

If A holds and the group interval lies below 0.185, the effect replicated at a smaller size.

**Arrangement.**
- **Attributed** to the arrangement of the substructure: both intervals above 0.
- **Not attributed:** both upper limits below 0.093.
- **Unresolved:** anything else.

**The question** ("do the CNNs respond to the angular arrangement of axion substructure,
independently of radial redistribution, in the direction of axion?") is answered *yes* only with
A **and** attributed. With A and not attributed, the CNNs respond to angular differences in the
light, but these do not come from how the substructure is arranged. A result is called robust
only if `_sim` and `_clean` have the same sign with both intervals excluding 0.
