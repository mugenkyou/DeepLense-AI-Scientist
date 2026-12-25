# Reproducing the results

The scripts find each other by their place in the project, so they run from a project checkout, not from
this folder. `scripts/phase3` needs both earlier script folders.

## 1. Check this package

```bash
sha256sum -c SHA256SUMS
```

The headline numbers can be recomputed from the raw scores with plain Python, no project code:

```python
import csv
from statistics import fmean
rows = [r for r in csv.DictReader(open("results/phase3/effects.csv")) if r["model"] == "trained"]
real = fmean(float(r["axion"]) - float(r["axion_rings"]) for r in rows)
smeared = fmean(float(r["smeared"]) - float(r["smeared_rings"]) for r in rows)
print(f"{len(rows)} rows: real {real:.3f}, smeared {smeared:.3f}, arrangement {real - smeared:.3f}")
# 20000 rows: real 0.252, smeared 0.279, arrangement -0.026
```

## 2. Environment

| | Used here |
|---|---|
| Project commit | `2bbc922db62ef6f2b1600de78f9bcb9c1ae151e0` |
| Scoring | Python 3.12.16, PyTorch 2.10.0+cu128, NumPy 2.4.6, NVIDIA RTX 3050 Ti Laptop GPU (4 GB) |
| Summary, tests, plots, CPU repeat | Python 3.12.16, PyTorch 2.13.0 (CPU), NumPy 2.4.6, Matplotlib 3.11.2, pytest 9.0.2 |
| Simulator | Python 3.10.22, lenstronomy 1.9.2, NumPy 1.26.4, SciPy 1.13.1, Astropy 5.3.4, colossus 1.4.2, pyHalo `64582dbd`, DeepLenseSim `a0c01910` |

The simulator image was built from the same version pins as the project's `sandbox/Dockerfile`, but not from that
file: it had another Python 3.10 base image and an extra scikit-learn. The generator refuses any other `lens.py`
(SHA-256 `ef006070...efc74`). A build from `sandbox/Dockerfile` itself was not tested.

**Checkpoints (external, not included):** `shift360_model1_checkpoints_v1.tar.gz` from the
[`v1.0.0-checkpoints` release](https://github.com/ThatKJ/deeplense-robustness-research/releases/tag/v1.0.0-checkpoints),
SHA-256 `cc42ac2b613125c6dc1f5f7c57b737bd1e5d1c3f21faae17dbc90565ed74c6a4`. The scripts check each file:

| File | SHA-256 |
|---|---|
| `cnn_medium_s4_seed0.pt` | `9cb35eaf127f2665bd2f0ccff67be04c9d5af7d300f9ea6c08b068b9a94e9859` |
| `cnn_medium_s4_seed1.pt` | `3a593700dabb45f6675037ce45ff6fff787984bcc12231562c8286380afb04e8` |
| `cnn_medium_s4_seed2.pt` | `65f260f94a5afa2c0c538df0ecdae1126df193eb82fe33430c1bbad0578871d6` |
| `cnn_medium_s4_seed3.pt` | `1d261182b98d7c53df612e3934deacbfaf02f4c2cf1a3da0dfec406d911a7672` |
| `cnn_medium_s4_seed4.pt` | `d44311f10af530cad4bf0975f243d2c070622ca22cbc0a6907a446cdac92565e` |
| `radial_baseline.npz` | `b50a111f1c44541b6dd576f030d9229e158b8b91ed53b0320e199f9c8af8a99b` |

## 3. Install into a checkout

Use a **fresh** checkout, either of the commit above or of the branch that holds this folder, which starts from it.
Run from its root with `PKG` set to this folder, for example `PKG=issue-865-research-submission`. This creates new
folders and files in the checkout, and none of them should be committed.

<!-- install -->
```bash
mkdir -p issue_865_phase2 issue_865_phase3 scripts/issue_865 docs/issue_865_saliency/figures
for n in 2 3; do
  for d in scripts tests results figures; do cp -r "$PKG/$d/phase$n" issue_865_phase$n/$d; done
  mv issue_865_phase$n/results/logs issue_865_phase$n/logs
  cp "$PKG"/provenance/phase$n/* issue_865_phase$n/
done
cp "$PKG/PROTOCOL.md" issue_865_phase3/
cp "$PKG"/scripts/phase1/*.py scripts/issue_865/
cp "$PKG"/tests/phase1/*.py tests/
cp "$PKG"/results/phase1/* "$PKG"/provenance/phase1/* docs/issue_865_saliency/
cp "$PKG"/figures/phase1/* docs/issue_865_saliency/figures/
sha256sum -c issue_865_phase3/protocol.sha256
```

## 4. Phase 3 commands

`WORK` is a scratch folder outside the checkout (about 1.5 GB; it also holds Phase 1's `bench`). `CKPT` holds the
checkpoints. The commands write results to `NEW`, so the originals stay available for comparison.

```bash
export PYTHONPATH=src
S=issue_865_phase3/scripts; mkdir -p NEW

# Simulator environment: render (under 20 minutes with 8 workers; finished files are skipped)
python $S/render_groups.py WORK/phase3_old     --namespace 2   --groups 100
python $S/render_groups.py WORK/phase3_regress --namespace 2   --groups 10 --workers 1
python $S/render_groups.py WORK/phase3         --namespace 865 --groups 1000
python $S/render_groups.py WORK/phase3_ss3     --namespace 865 --groups 200 --supersampling 3
python $S/check_renders.py WORK/phase3 NEW/check_renders.json

# GPU environment: score (the three parts took 11 minutes side by side)
for i in 0 1 2; do python $S/angular_effect.py --renders WORK/phase3 --checkpoints CKPT --out WORK/phase3_parts --device cuda --part $i/3; done
python $S/angular_effect.py --renders WORK/phase3_ss3 --checkpoints CKPT --out WORK/phase3_parts_ss3 --device cuda
python $S/angular_effect.py --renders WORK/phase3 --checkpoints CKPT --out WORK/phase3_parts_random --device cuda --kinds random --part 0/10
python $S/angular_effect.py --renders WORK/phase3_old --checkpoints CKPT --out WORK/phase3_old/parts --device cuda

# Project environment: summarise, check, plot
python $S/summarize_phase3.py --parts WORK/phase3_old/parts --renders WORK/phase3_old --out WORK/phase3_old/res
python $S/summarize_phase3.py --parts WORK/phase3_parts --renders WORK/phase3 --parts-ss3 WORK/phase3_parts_ss3 --out NEW
for s in 0 1 2 3 4; do python $S/cpu_check.py --renders WORK/phase3 --checkpoints CKPT --out WORK/phase3_cpu --seed $s; done
python $S/post_checks.py --renders WORK/phase3 --checkpoints CKPT --out NEW     # needs the GPU
python $S/plot_phase3.py --renders WORK/phase3 --old-summary WORK/phase3_old/res/summary.json --out NEW --figures NEW/figures
python $S/verify_phase3.py --work WORK --checkpoints CKPT --out NEW             # see section 5
```

`verify_phase3.py` also reads `WORK/bench/renders.npz` from Phase 1. `BENCH` is a new folder outside the checkout:

```bash
# Simulator environment
python scripts/gen_model1_distribution_shift.py BENCH --groups 100 --include-observational
python scripts/issue_865/render_counterfactuals.py BENCH WORK/bench --workers 8
```

GPU values differ from the CPU by up to 0.009 logits each, so repeated scores will not be byte-identical on other
hardware. The averages agree to 0.0002. Tests: see `tests/README.md`.

Commands for Phases 1 and 2 are in the header of each script. Those phases are here as background and as code
that Phase 3 imports; their full pipelines were not rerun for this package.

### What was tested for this package

In a clean export of the commit above, on the original machine and with the original renders, scores and checkpoints:

| Step | Outcome |
|---|---|
| Install commands of section 3 | Work; protocol and frozen script hashes match |
| Tests | Phase 3: 15 passed. Phase 2: 9 passed. Phase 1: 13 passed. `tests/test_saliency.py`: 87 passed, 3 skipped |
| Headline snippet of section 1 | Prints the line shown there |
| `summarize_phase3.py` | All five output files byte-identical to `results/phase3/` |
| `plot_phase3.py` | All four figures byte-identical to `figures/phase3/` |
| `verify_phase3.py` without the reports | Stops with a missing-file error, as section 5 says |
| `verify_phase3.py` with the reports put back | All 19 final checks pass, output byte-identical. The original 0.005 GPU limit is not one of them and still fails (section 5) |

Rendering and GPU scoring were not repeated for this package, and nothing was run on another machine.

## 5. Missing, or not verifiable from this package

**Left out on purpose**

- The three reports. `verify_phase3.py` hashes the two earlier ones (`provenance/phase3/earlier_files.sha256`), so it
  **stops with a missing-file error until they are put back** at `docs/issue_865_saliency_investigation.md` and
  `docs/issue_865_phase2_report.md`. Its original output is `results/phase3/verification.json`.
- The phase 3 folder's own `README.md`, replaced by this file. The original manifests in `provenance/` still list it and the
  report, and use the original folder layout. Check this package with the top-level `SHA256SUMS`.
- Renders and attribution maps (about 1.8 GB). Their hashes are in `provenance/phase2/SHA256SUMS` and
  `provenance/phase3/SHA256SUMS`, under `work/`.
- Checkpoints (external, section 2) and project code (at the commit in section 2).

**Cannot be verified**

- *When the protocol was frozen.* `results/phase3/logs/freeze.txt` and `score_start.txt` show it hashed before scoring,
  but these are local files, not a public commit.
- *Overlap with the CNNs' training images.* They were not available. Only random seeds were compared.
- *The first, failed verification run.* Its log was overwritten by the final one. Two checks failed at first: one counted
  repeats within a lens by mistake; the other compared GPU margins with float64 to 0.005 and **still fails on that limit**. It
  was replaced afterwards by a CPU check and a comparison of averages (`verification.json`, `post_checks.json`).
- *The benchmark manifest.* Mine has SHA-256 `208d9266...ce0a8`, the published one `a36f0932...82befe`. The manifest records the
  generating commit, so a difference is expected, but the two image lists were not compared for this package.

**Run once only:** the 1,000-lens GPU scoring. The CPU repeat covers one of its four noise draws.
