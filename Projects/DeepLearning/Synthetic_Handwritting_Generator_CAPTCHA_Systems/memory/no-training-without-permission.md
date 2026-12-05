---
name: no-training-without-permission
description: Never train or retrain any model in this project unless the user explicitly says so
metadata:
  type: feedback
---

Do not train (or retrain) any model, including short runs, unless the user explicitly says to.

**Why:** The user said "do not train any of the models, except I say otherwise." Training is slow on this CPU-only machine (the diffusion run took about 1 hour per 5 epochs) and the user has limited time.

**How to apply:** Do not run `cli/run_cosine_training.py`, `cli/cgan_training_cli.py`, the training notebooks, `train_cgan` or `train_diffusion` on real data. If a task seems to need training, say so and ask first. Sampling, FID evaluation and analysis of existing checkpoints are fine. Related: [[diversity-check-one-percent-figure]].
