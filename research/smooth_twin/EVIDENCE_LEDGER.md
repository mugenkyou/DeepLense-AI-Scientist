# Evidence ledger

| Claim | Evidence | Source | Verification | Confidence |
|---|---|---|---|---|
| The Phase 4 twin matches the Einstein radius only | Verified from source code | `effective_radius`, `build_group` in `analysis/render.py` | Read, and radial light compared | High |
| Real minus twin is +0.689 [0.533, 0.846] for L ≥ 0.5″ | Recomputed from published logits | `results/reanalysis.json` | New code; mean equals the published value | High |
| The response vanishes for L ≥ 1.8″ | Measured, exploratory | `results/reanalysis.json`, 225 lenses | Interval over networks and lenses | Medium until confirmed |
| It vanishes although the images differ at S/N 16 | Measured | same | Published S/N values | High |
| The smeared vortex gives the same curve | Measured, exploratory | same | Largest gap 0.065 logits | High |
| The size of the radial-light gap does not explain it | Measured | same: gap 3.6% to 2.3%, response 1.74 to −0.03 | Same data | High |
| So the response follows the radial **mass** profile | Inferred | the three rows above | See the critical review | Medium |
| No first-round candidate matches the radial light | Measured | `results/acceptance.json` | Preset criteria | High |
| 9 annuli cannot match it, 18 can with negative mass | Measured, after the first pilot | `results/fit_limit.json` | More iterations, no pull | High for this fit |
| 18 positive annuli pass every criterion | Measured | `results/acceptance2.json` | New lenses, unchanged criteria | High for 14 lenses |
| Networks use nothing beyond radial light | Hypothesis | | Needs the protocol | Open |
