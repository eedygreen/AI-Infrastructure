---
name: diversity-check-one-percent-figure
description: "Evaluation notebook's \"about 1%\" diversity wording comes from 0.004 vs 0.302 on the cGAN checkpoint; may drift if cGAN is retrained"
metadata:
  node_type: memory
  type: project
  originSessionId: 9312feab-8329-404d-bb58-61933d656d90
  modified: 2026-12-03T14:17:51.855Z
---

The "about 1%" figure in the evaluation notebook's diversity-check text comes from a run on the user's cGAN checkpoint: 0.004 against 0.302. The diversity cell prints this number when run.

**Why:** The checkpoint is fixed, so the printed value should come out about the same each run. If the cGAN is retrained, the numbers change and the "about 1%" wording could become wrong.

**How to apply:** When editing the diversity text in `03_evaluation.ipynb` (or after any cGAN retraining), re-run the diversity cell and check that the wording still matches the printed numbers. Project: Synthetic_Handwritting_Generator_CAPTCHA_Systems (added in commit `8d2f9cf`).

**Update 2026-12-04:** The 0.004 vs 0.302 figure is for the original (legacy) cGAN checkpoints `cgan_generator_*.pt`, which remain unchanged. A collapse-resistant cGAN (`DiverseGenerator`, checkpoints `cgan_fixed_generator_*.pt`) was trained separately: spread 0.310 vs real 0.302, FID 36.14 (legacy cGAN 257.22). `03_evaluation.ipynb` still evaluates the legacy cGAN unless updated. See results/cgan_z_sensitivity_fixed.json.
