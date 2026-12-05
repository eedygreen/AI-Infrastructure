"""
Measure how the diffusion model's FID changes with its noise schedule and its number of sampling steps.

FID (Frechet Inception Distance) scores how close generated digits are to real MNIST; lower is
better. Each experiment generates 2,500 digits (250 per digit class) and compares them with the
first 250 real MNIST test images of every digit, the same protocol as 03_evaluation.ipynb.

Two experiments:

  schedule   Linear vs cosine noise schedule, scored at the same number of training epochs
             (default 10), plus the fully trained linear model for reference. Needs the
             diffusion_unet_epoch<N>.pt and diffusion_unet_cosine_epoch<N>.pt checkpoints.
             Writes results/schedule_fid.json.

  steps      FID for 10, 25, 50, 100 and 200 reverse sampling steps with the trained linear
             model. Shows how many steps are needed before the quality stops improving.
             Writes results/fid_vs_steps.json and results/fid_vs_steps.png.

Nothing is trained, but sampling is slow on a CPU (each experiment takes tens of minutes). Run it
from the project root:

    python -m cli.evaluate_diffusion_variants schedule
    python -m cli.evaluate_diffusion_variants steps
    python -m cli.evaluate_diffusion_variants schedule --epochs 5
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import datasets, transforms
from tqdm import tqdm

from model.diffusion import ConditionalUNet
from training.train_diffusion import sample_images_respaced
from utils.checkpoint import load_checkpoint

NUM_CLASSES = 10
N_PER_CLASS = 250
CHUNK = 500
CKPT = "../checkpoints"
RESULTS = "results"


def real_subset():
    mnist = datasets.MNIST(
        root="../data",
        train=False,
        download=True,
        transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]),
    )
    idx = torch.cat(
        [(mnist.targets == c).nonzero(as_tuple=True)[0][:N_PER_CLASS] for c in range(NUM_CLASSES)]
    )
    return torch.stack([mnist[i][0] for i in idx.tolist()])


def load_model(path, device):
    model = ConditionalUNet(num_classes=NUM_CLASSES).to(device)
    load_checkpoint(model, path=path, map_location=device)
    return model.eval()


def generate(model, device, schedule, steps, seed=0):
    labels = torch.arange(NUM_CLASSES).repeat_interleave(N_PER_CLASS)
    torch.manual_seed(seed)
    chunks = []
    for i in tqdm(range(0, len(labels), CHUNK), desc=f"sampling {schedule} steps={steps}"):
        imgs, _ = sample_images_respaced(
            model,
            device,
            steps=steps,
            num_samples=len(labels[i : i + CHUNK]),
            class_labels=labels[i : i + CHUNK],
            schedule=schedule,
        )
        chunks.append(imgs.cpu())
    return torch.cat(chunks)


def to_rgb01(imgs):
    return ((imgs.repeat(1, 3, 1, 1) + 1) / 2).clamp(0, 1)


class FidScorer:
    """Computes the real-image statistics once and scores any number of generated sets."""

    def __init__(self, real, device, batch_size=128):
        self.device, self.batch_size = device, batch_size
        self.fid = FrechetInceptionDistance(normalize=True, reset_real_features=False).to(device)
        self._update(to_rgb01(real), real=True)

    def _update(self, imgs, real):
        for i in range(0, imgs.size(0), self.batch_size):
            self.fid.update(imgs[i : i + self.batch_size].to(self.device), real=real)

    def score(self, fake):
        self._update(to_rgb01(fake.clamp(-1, 1)), real=False)
        value = self.fid.compute().item()
        self.fid.reset()  # keeps the real statistics
        return value


def save_json(name, data):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {path}")


def run_schedule(device, scorer, args):
    runs = [
        ("linear, epoch %d" % args.epochs, f"{CKPT}/diffusion_unet_epoch{args.epochs}.pt", "linear"),
        ("cosine, epoch %d" % args.epochs, f"{CKPT}/diffusion_unet_cosine_epoch{args.epochs}.pt", "cosine"),
        ("linear, epoch 40 (final)", f"{CKPT}/diffusion_unet_epochfinal.pt", "linear"),
    ]
    results = {}
    for label, path, schedule in runs:
        model = load_model(path, device)
        results[label] = scorer.score(generate(model, device, schedule, steps=200))
        print(f"{label}: FID {results[label]:.2f}")
    save_json("schedule_fid.json", results)


def run_steps(device, scorer, args):
    model = load_model(f"{CKPT}/diffusion_unet_epochfinal.pt", device)
    steps_list = [10, 25, 50, 100, 200]
    fids = []
    for steps in steps_list:
        fids.append(scorer.score(generate(model, device, "linear", steps)))
        print(f"steps={steps}: FID {fids[-1]:.2f}")
    save_json("fid_vs_steps.json", dict(zip(map(str, steps_list), fids)))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(steps_list, fids, marker="o")
    ax.set_xlabel("Reverse sampling steps (T)")
    ax.set_ylabel("FID (lower is better)")
    ax.set_title("FID vs number of sampling steps\n(linear schedule, model trained with T=200)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS, "fid_vs_steps.png")
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m cli.evaluate_diffusion_variants",
        description="Compute FID for the diffusion model across noise schedules or sampling step "
        "counts. Writes JSON (and a PNG for 'steps') to results/. Nothing is trained.",
    )
    parser.add_argument(
        "experiment", choices=["schedule", "steps"],
        help="'schedule' compares the linear and cosine schedules; 'steps' plots FID against the "
        "number of sampling steps",
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="for 'schedule': the training epoch of the linear and cosine checkpoints to compare "
        "(default: 10)",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorer = FidScorer(real_subset(), device)
    {"schedule": run_schedule, "steps": run_steps}[args.experiment](device, scorer, args)


if __name__ == "__main__":
    main()
