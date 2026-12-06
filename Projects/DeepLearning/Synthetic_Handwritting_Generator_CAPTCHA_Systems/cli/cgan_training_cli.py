"""
Train the conditional GAN (cGAN) that generates handwritten digits 0-9.

This is the command-line version of 01_cGAN_training.ipynb. It trains the `Generator` and
`Discriminator` from model/cgan.py on MNIST. By default it also adds the diversity penalty,
which pushes the generator to draw different images of the same digit from different random
noise, so it does not repeat one image per digit.

Checkpoints are written to ../checkpoints every 10 epochs, plus a final one:
    cgan_generator_epoch10.pt ... cgan_generator_epochfinal.pt   (and the same for the discriminator)
Existing files with those names are overwritten, including the ones 03_evaluation.ipynb loads.
Copy them elsewhere first if you want to keep them.

Training is slow on a CPU. Run it from the project root:

    python -m cli.cgan_training_cli                          # 50 epochs, diversity penalty on
    python -m cli.cgan_training_cli --epochs 10              # shorter run
    python -m cli.cgan_training_cli --diversity-weight 0     # plain cGAN loss, no penalty
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim

from data_utils.dataloader import get_mnist_loaders
from model.cgan import Discriminator, Generator
from training.train_cgan import train_cgan
from utils.checkpoint import save_checkpoint

CHECKPOINT_DIR = "../checkpoints"
Z_DIM, NUM_CLASSES = 100, 10


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m cli.cgan_training_cli",
        description="Train the cGAN on MNIST and save checkpoints to ../checkpoints "
        "(overwrites existing cgan_generator_* and cgan_discriminator_* files).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="number of passes over MNIST (default: 50)")
    parser.add_argument(
        "--diversity-weight", type=float, default=1.0,
        help="strength of the penalty that keeps images of one digit from looking alike; "
        "0 turns it off (default: 1.0)",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="images per training step (default: 128)")
    parser.add_argument("--lr", type=float, default=0.0002, help="Adam learning rate (default: 0.0002)")
    parser.add_argument("--seed", type=int, default=0, help="random seed, for repeatable runs (default: 0)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    existing = [
        f for f in ("cgan_generator_epochfinal.pt", "cgan_discriminator_epochfinal.pt")
        if os.path.exists(os.path.join(CHECKPOINT_DIR, f))
    ]
    if existing:
        print(f"Note: this run will overwrite existing checkpoints in {CHECKPOINT_DIR}: {', '.join(existing)}")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")
    train_loader, _ = get_mnist_loaders(batch_size=args.batch_size)

    generator = Generator(z_dim=Z_DIM, num_classes=NUM_CLASSES).to(device)
    discriminator = Discriminator(num_classes=NUM_CLASSES).to(device)
    opt_g = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    train_cgan(
        generator, discriminator, train_loader, opt_g, opt_d, nn.BCELoss(), device,
        z_dim=Z_DIM, num_classes=NUM_CLASSES, epochs=args.epochs,
        diversity_weight=args.diversity_weight,
    )
    save_checkpoint(generator, opt_g, epoch="final", name="cgan_generator")
    save_checkpoint(discriminator, opt_d, epoch="final", name="cgan_discriminator")


if __name__ == "__main__":
    main()
