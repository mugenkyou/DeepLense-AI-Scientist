# Do the CNNs respond to the angular arrangement of axion substructure?

Supporting material for ML4SCI/DeepLense-AI-Scientist issue #865. The research report is not included.
Data, scripts, protocols and figures are byte-for-byte copies of the originals. Only this file,
`REPRODUCIBILITY.md`, `tests/README.md`, `.gitattributes` and `SHA256SUMS` were written for this package.

**Result in one line** (`results/phase3/summary.json`): on 1,000 unseen lenses the angular effect is 0.252
logits, but a lens whose substructure is smeared into circles gives 0.279, so the effect is not attributed to
the arrangement.

| Path | Contents |
|---|---|
| `PROTOCOL.md` | Phase 3 protocol and decision rules, frozen before scoring |
| `REPRODUCIBILITY.md` | Environment, commands, hashes, and what cannot be verified from here |
| `scripts/phase3/` | Rendering, scoring, summary, verification, checks and plots for the unseen-lens test |
| `scripts/phase2/`, `scripts/phase1/` | Earlier code. Phase 3 imports from both |
| `results/phase3/` | `effects.csv` (every lens, seed and noise draw), `per_group.csv`, `per_seed.csv`, `groups.csv` (lens parameters), `summary.json`, `verification.json`, `post_checks.json`, `check_renders.json`, `logs/` |
| `results/phase3_extra/` | Raw scores behind the side results: Phase 2 lenses rescored, supersampled lenses, randomised CNNs, CPU repeat, render settings |
| `results/phase2/`, `results/phase1/` | Results of the earlier phases |
| `figures/phase3/` | `angular_effect`, `by_vortex_length`, `construction`, `sensitivity` |
| `figures/phase2/`, `figures/phase1/` | Earlier figures |
| `tests/` | Tests for all three phases, with instructions |
| `provenance/` | Earlier protocols, protocol hashes and the original hash manifests |
| `SHA256SUMS` | Hash of every file in this package |

To see the numbers, start with `results/phase3/summary.json` and `figures/phase3/angular_effect.png`.

Names used in the files: `angular` is the primary effect, `angular_smeared` the same for the smeared control, and
`arrangement` their difference. Endings `_sim` and `_clean` mean newly drawn counts and no noise.
