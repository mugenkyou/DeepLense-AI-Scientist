# Reproducing the checks, and running the study

`DATA` is a folder outside the repository. Run from `research/cross_architecture/analysis`.

## 1. Environments

| | Used here |
|---|---|
| Simulator | Docker image `gsoc-sim:1`, id `sha256:7bdff94a799e…`, local build; Python 3.10.22, lenstronomy 1.9.2, NumPy 1.26.4, SciPy 1.13.1, pyHalo 0.1.0. Same `lens.py` SHA-256 (`ef006070…efc74`) as `sandbox/Dockerfile` pins; the generator refuses any other |
| Networks | Python 3.12.16, PyTorch 2.10.0+cu128, NumPy 2.4.6, SciPy, Matplotlib; `PYTHONPATH=<repo>/src` |
| Machine | Windows 11, i7-11800H, 16 GB, RTX 3050 Ti laptop GPU (4 GB) |

SciPy and Matplotlib are not project dependencies; install them in a separate environment.

## 2. Checkpoints

From [ThatKJ/deeplense-robustness-research](https://github.com/ThatKJ/deeplense-robustness-research/releases): unpack
`v1.0.0-checkpoints` into `DATA/v1` and `v2.0.0-phase4-checkpoints` into `DATA/v2`. Every file is checked against `checkpoints.json`.

## 3. Checks (no study image)

```bash
# simulator environment
python render_nominal.py DATA/d1_nominal.npz                       # 300 images, about 3 min
python render.py DATA/d1/parity866 --namespace 866 --groups 20
python render.py DATA/d1/pilot8670 --namespace 8670 --groups 60    # about 30 s with 6 workers

# network environment
python check_render_parity.py DATA/d1/parity866 <stored phase4/main> ../results/render_parity.json
python validate_loader.py --data DATA --device cuda --out ../results/loader_validation_gpu    # "moved": 0 in every row
python check_precision.py --data DATA --gpu ../results/loader_validation_gpu.npz --out ../results/precision.json
python blind_scale.py ../results/loader_validation_gpu.npz ../results/blind_scale.json
python phase4_reanalysis.py <phase4 results> ../results/phase4_reanalysis.json                # -0.0418 and 0.6894
python simulate_design.py ../results/design_simulation.json                                   # first draft, four arms
python simulate_design.py ../results/design_simulation_two_arms.json 2                        # the protocol's two arms
python training_status.py DATA/v2/phase4_checkpoints_v2/meta ../results/training_status.csv
python seed_check.py ../results/seed_check.json 20261213 20261214 20261215 20261216 20261217
python score.py --renders DATA/d1/pilot8670 --data DATA --out DATA/d1/pilot8670_random --random
python analyse.py DATA/d1/pilot8670_random ../results/dry_run_untrained_two_arms.json
python plot_design.py ../results ../figures/design.png
python -m pytest ../tests                                          # 19 passed
```

The stored Phase 4 renders are not published. Without them, render namespace 866 with the Phase 4 scripts first (branch
`research/issue-865-spatial-coherence`, `fee9a61`).

## 4. The study itself, only after the protocol is agreed

```bash
python render.py DATA/d1/main867 --namespace 867 --groups 1200 --workers 8
python score.py --renders DATA/d1/main867 --data DATA --out DATA/d1/main867_scores --protocol-url <issue comment URL>
python analyse.py DATA/d1/main867_scores ../results/main.json
```

## Run history

- `results/dry_run_untrained.json` comes from the first draft, with four arms in the Holm family. It is kept unchanged. The new file holds the same scores and
  intervals, with the new roles.
- The nominal render was run once, single-threaded, beside the parity render: 3.5 minutes for both.
- `validate_loader.py` first stopped on a missing `pydantic_ai`; the project's locked dependencies were then installed. No other failure.
- `precision.json` was made in two parts with `--arms` and merged.
- The pilot has 60 lenses; only the long vortices among them were scored, with untrained weights.
