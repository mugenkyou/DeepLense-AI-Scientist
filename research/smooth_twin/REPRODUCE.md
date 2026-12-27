# Reproducing

Environments and checkpoints: as in `research/cross_architecture/REPRODUCE.md` on branch `research/cross-architecture-vortex`
(simulator image with lenstronomy 1.9.2 and `lens.py` SHA-256 `ef006070…efc74`; Python 3.12, PyTorch 2.10.0+cu128, NumPy 2.4.6,
SciPy, Matplotlib). Run from `research/smooth_twin/analysis`; `DATA` is outside the repository.

```bash
# Published logits (branch research/issue-865-spatial-coherence, fee9a61). main_scores is not published:
# it holds the radial light profiles and comes from Phase 4's score.py.
python reanalysis.py <phase4_spatial_coherence/results> <phase4 main_scores> ../results/reanalysis.json

# simulator environment, each under a minute with 8 to 10 workers
python controls.py  DATA/d2/pilot8680.json --namespace 8680 --groups 48
python fit_limit.py DATA/d2/fit_limit.json
python controls2.py DATA/d2/pilot8681.json --namespace 8681 --groups 48
python render_matched.py DATA/d2/pilot8680 --namespace 8680 --groups 48

# network environment; the JSON files above are copied to ../results as pilot_controls.json, fit_limit.json, pilot2_controls.json
python accept.py ../results/pilot_controls.json  ../results/acceptance.json      # all four "accepted": False
python accept.py ../results/pilot2_controls.json ../results/acceptance2.json     # "positive" accepted
python score.py --renders DATA/d2/pilot8680 --data DATA --out DATA/d2/pilot8680_random --random
python analyse.py DATA/d2/pilot8680_random ../results/dry_run_untrained_sensitivity.json     # "not assessable"; dry_run_untrained.json is the earlier version
python annular_density.py ../results/pilot2_controls.json ../results/annular_density.json ../figures/annular_density.png
python annular_density.py DATA/d2/pilot8680 ../results/annular_density_first_lenses.json <any.png>
python plot.py ../results ../figures
python -m pytest ../tests                                                        # 15 passed
```

Dry run of the length test, on 60 pilot lenses rendered with `render.py` (namespace 8670):

```bash
python score.py --renders DATA/d1/pilot8670 --data DATA --out DATA/d2/pilot8670_random_all --random --min-length 0
python analyse.py --length-test DATA/d2/pilot8670_random_all ../results/dry_run_length_untrained.json   # "not assessable"
```

**The study, only after the protocol is agreed:** `render_matched.py DATA/d2/main868 --namespace 868 --groups 1200`, then `score.py` with
`--protocol-url <issue comment URL>` in place of `--random`, then `analyse.py`. Length test: the same on the images of namespace 867, with `--min-length 0` and `--length-test`.

`analysis/render.py`, `nets.py`, `score.py`, `crossed.py` and `checkpoints.json` come from the cross-architecture branch, so that each branch
stands alone.
