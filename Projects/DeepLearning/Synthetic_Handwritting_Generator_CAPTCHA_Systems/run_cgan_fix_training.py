"""
run_cgan_fix_training.py
------------------------
Trains the collapse-resistant cGAN (DiverseGenerator + MinibatchDiscriminator, with the
cosine diversity penalty) using the same settings as 01_cGAN_training.ipynb. Checkpoints
are saved as cgan_fixed_generator_* / cgan_fixed_discriminator_*, so the original cGAN
checkpoints are never overwritten.

Usage (from the project root):
    python run_cgan_fix_training.py --epochs 50 --diversity-weight 1.0
"""

import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from data_utils.dataloader import get_mnist_loaders
from model.cgan import DiverseGenerator, MinibatchDiscriminator
from training.train_cgan import train_cgan
from utils.checkpoint import save_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--diversity-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, _ = get_mnist_loaders(batch_size=128)

    generator = DiverseGenerator().to(device)
    discriminator = MinibatchDiscriminator().to(device)
    opt_g = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    train_cgan(
        generator, discriminator, train_loader, opt_g, opt_d, nn.BCELoss(), device,
        z_dim=100, num_classes=10, epochs=args.epochs,
        diversity_weight=args.diversity_weight,
        g_name="cgan_fixed_generator", d_name="cgan_fixed_discriminator",
    )
    save_checkpoint(generator, opt_g, epoch="final", name="cgan_fixed_generator")
    save_checkpoint(discriminator, opt_d, epoch="final", name="cgan_fixed_discriminator")


if __name__ == "__main__":
    main()
