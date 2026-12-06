# Conditional Generative Models for Handwritten CAPTCHAs

Bots that guess login codes or flood a login page can be slowed down by CAPTCHAs, but a CAPTCHA
needs a steady supply of fresh, varied handwritten digits. This project trains two conditional
generative models on MNIST that draw a handwritten digit on request, and checks whether their
digits are good enough to be useful.

- **Conditional GAN (cGAN):** a generator and a discriminator trained against each other. It draws
  an image in a single pass.
- **Conditional diffusion model:** a UNet that learns to remove noise step by step. It draws an
  image by denoising random noise over 200 steps.

"Conditional" means you choose the digit (0-9) and the model draws it.

The goal is to support security teams that need to stop automated bots, and login pages that need
to prevent automated login attempts (see `docs/mission.md`).

## Results

These are the **current results** for the models trained so far. They will change when a model is
retrained, because training is random and each number comes from a single run. The source of every
number is `03_evaluation.ipynb` (FID, variety and classifier accuracy) and the files in `results/`
(noise schedule, sampling steps and cGAN noise analysis). Re-run those notebook cells, or the
`cli.analyze_cgan_z_sensitivity` and `cli.evaluate_diffusion_variants` tools, after retraining and
update the numbers below.

Both models are scored on 2,500 images (250 per digit) against real MNIST digits.

| Model | FID (lower is better) | Classifier accuracy on real MNIST |
|---|---|---|
| cGAN | 36.53 | 96.1% |
| Conditional diffusion | 27.92 | 94.3% |

- **FID** (Frechet Inception Distance) measures how close the generated digits are to real ones, in
  both realism and variety.
- **Classifier accuracy** is the share of real MNIST test digits that a small CNN classifies
  correctly after being trained only on one model's synthetic digits. It shows how useful the
  synthetic data is.
- Diffusion has the better FID, and the cGAN is slightly ahead on classifier accuracy. Each number
  comes from one run, so treat the 1.8-point accuracy gap as a modest edge.
- A first version of the cGAN collapsed onto one image per digit. The current one draws varied
  digits. The reasons, and the checks that show it, are in `03_evaluation.ipynb`.
- Diffusion extras: a cosine noise schedule reached FID 30.55 after 10 epochs against 56.31 for the
  linear schedule. FID falls as sampling uses more steps: 163.7, 111.6, 62.1, 34.5 and 27.2 for
  10, 25, 50, 100 and 200 steps (see `results/`).

## Setup

You need Python 3.10 or newer. The code runs on a CPU, which is slow for training, and uses a GPU
(CUDA) if one is available.

```bash
pip install -r requirements.txt
```

`requirements.txt` lists everything the notebooks, the `cli/` tools and the tests need, pinned to
the versions this project was developed with. The scripts download MNIST
automatically to `../data`, and they save and load model checkpoints in `../checkpoints`, both
next to this project folder. Checkpoints (`*.pt`) are not stored in git, so train the models first
or place your own checkpoints there.

Run every command below from the project root (this folder).

## Using the notebooks

Run the notebooks in order. Each one imports the code in the folders listed under Project
structure.

| Notebook | What it does |
|---|---|
| `00_data_preparation.ipynb` | Downloads MNIST and shows sample digits. |
| `01_cGAN_training.ipynb` | Builds the cGAN, trains it, and shows the generated digits for each class. Writes `cgan_generator_*.pt` and `cgan_discriminator_*.pt`. |
| `02_diffusion_training.ipynb` | Builds the diffusion model, trains it, and samples digits. Writes `diffusion_unet_*.pt`. |
| `03_evaluation.ipynb` | Compares real, cGAN and diffusion digits, computes FID, checks within-class variety, and trains a classifier on each model's synthetic digits and tests it on real MNIST. |

Run each notebook from the top to the bottom in one session. If you re-run the training cell,
re-run the cell that creates the models and optimizers first, so the optimizer and the model are
the same objects.

`03_evaluation.ipynb` caches the 2,500 diffusion images in `../checkpoints/diff_subset_2500.pt`,
because sampling them takes about half an hour on a CPU. Delete that file to regenerate them, for
example after retraining the diffusion model.

## Using the command line

The `cli/` tools do the same jobs without a notebook. Install the project once and use the
`captcha` command, or run the tools as modules from the project root. Add `--help` to see all
options.

```bash
pip install -e .        # adds the `captcha` command
captcha generate 4827   # same as: python -m cli.generate_captcha 4827
```

| `captcha` command | Module it runs |
|---|---|
| `captcha train-cgan` | `python -m cli.cgan_training_cli` |
| `captcha train-diffusion` | `python -m cli.run_cosine_training` |
| `captcha analyze-cgan` | `python -m cli.analyze_cgan_z_sensitivity` |
| `captcha evaluate-diffusion` | `python -m cli.evaluate_diffusion_variants` |
| `captcha generate` | `python -m cli.generate_captcha` |

| Command | What it does |
|---|---|
| `python -m cli.cgan_training_cli` | Trains the cGAN (50 epochs by default). Overwrites existing `cgan_*` checkpoints. |
| `python -m cli.run_cosine_training` | Trains the diffusion model with the cosine noise schedule (10 epochs by default). |
| `python -m cli.analyze_cgan_z_sensitivity` | Checks whether the cGAN's output changes when its random noise changes, for every saved checkpoint. Writes `results/cgan_z_sensitivity.json` and `.png`. |
| `python -m cli.evaluate_diffusion_variants schedule` or `steps` | Computes diffusion FID for the linear and cosine schedules, or for different numbers of sampling steps. Writes to `results/`. |
| `python -m cli.generate_captcha 4827` | Draws a handwritten CAPTCHA image for a 4-digit code and saves it as `captcha.png`. |

Examples:

```bash
python -m cli.cgan_training_cli --epochs 10 --diversity-weight 1.0
python -m cli.generate_captcha 4827 --out my_captcha.png --seed 1
python -m cli.analyze_cgan_z_sensitivity --fid
```

`generate_captcha` needs a trained diffusion checkpoint at
`../checkpoints/diffusion_unet_epochfinal.pt`.

## Project structure

```text
Synthetic_Handwritting_Generator_CAPTCHA_Systems/
|-- 00_data_preparation.ipynb       load and look at MNIST
|-- 01_cGAN_training.ipynb          train the cGAN
|-- 02_diffusion_training.ipynb     train the diffusion model
|-- 03_evaluation.ipynb             FID, variety checks, classifier test
|-- cli/                            command-line tools and the `captcha` command (see above)
|-- model/
|   |-- cgan.py                     Generator and Discriminator (plus the earlier Legacy versions)
|   `-- diffusion.py                ConditionalUNet and its building blocks
|-- training/
|   |-- train_cgan.py               adversarial training loop, optional diversity penalty
|   `-- train_diffusion.py          noise schedules, training, and sampling
|-- data_utils/dataloader.py        MNIST data loaders
|-- utils/                          checkpoint saving/loading and plotting helpers
|-- app_logging/                    shared logger
|-- results/                        saved FID and analysis outputs (JSON and PNG)
|-- tests/                          pytest suite
|-- docs/                           project mission and roadmap
|-- tasks/                          the implementation tasks
|-- memory/                         project notes for the AI assistant used on this project
```

### How the models work

- **cGAN (`model/cgan.py`).** The generator takes a random noise vector and a one-hot digit label,
  and outputs a 28x28 image. The noise is fed into every layer so it cannot be ignored. The
  discriminator takes an image and its label and outputs the probability that the image is real.
  It also sees how much the images in a batch vary within each digit, which exposes a generator
  that repeats the same image.
- **Diversity penalty (`training/train_cgan.py`).** When `diversity_weight` is above 0, the
  generator is penalised if two images of the same digit, made from different noise, look more
  alike than real digits do. It is on by default in `cli.cgan_training_cli` and off in the
  `train_cgan` function unless you set it.
- **Diffusion (`model/diffusion.py`, `training/train_diffusion.py`).** Training adds noise to real
  images and teaches the UNet to predict that noise, given the noise level and the digit.
  Sampling starts from pure noise and removes it step by step. The noise schedule can be `linear`
  or `cosine`.

## Tests

```bash
python -m pytest tests/
```

The tests check the model shapes, the training steps on tiny inputs, the noise schedules, the
CAPTCHA composition and the command-line tools. They do not train real models.

## Further reading

- `docs/mission.md`: what the project is for and what success looks like.
- `docs/roadmap.md`: the project phases.
- `03_evaluation.ipynb`: the full analysis, its limits and the suggested next steps, including a
  convolutional cGAN and spectral normalisation or WGAN-GP.
