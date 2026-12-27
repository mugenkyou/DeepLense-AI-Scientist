# Evidence ledger

| Claim | Evidence | Source | Verification | Confidence |
|---|---|---|---|---|
| Trained checkpoints exist for ResNet, C4 and hybrid, five seeds each | Independently reproduced | `analysis/checkpoints.json`, release v2.0.0 | SHA-256 of 35 files against #945 | High |
| The loader and preprocessing are right for every architecture | Independently reproduced | `results/loader_validation_gpu.json` | 35 of 35 confusion matrices equal #945 | High |
| CPU and GPU agree to 1.6e-5 logits without TF32 | Measured | `results/precision.json` | 30 images per network | High for these images |
| The renderer equals Phase 4's | Measured | `results/render_parity.json` | Bit comparison, 20 lenses | High |
| Study seeds are new | Measured | `results/seed_check.json` | Set intersection | High for documented seeds |
| Real minus smeared is −0.042 [−0.068, −0.015] for the five known networks | Independently recomputed from published data | `results/phase4_reanalysis.json` | New code on Phase 4 logits | High |
| ResNet and C4 logits are 1.7 and 2.2 times as spread | Measured | `results/blind_scale.json` | 200 standard images, five networks each | High for the class gap |
| The same factor applies to their vortex response | Hypothesis | | Needs the study | Unknown |
| A fixed 0.1-logit limit would mostly miss a Phase-4-like C4 network | Inferred (simulation) | `results/design_simulation_two_arms.json`; first draft: `results/figure_power_curve.csv` | Depends on the row above and on CNN variances | Medium |
| The combined interval covers 93 to 95% | Measured (simulation) | `results/design_simulation.json` | 14 settings, 2,000 repeats, Gaussian components | High under that model |
| The hybrid had not finished training | Reported by #945 | `results/training_status.csv`, from the release metadata | All five: stalled to epoch 15, training accuracy 56 to 67% | High |
| The missing arrangement effect generalises | **Not tested** | | | None |
