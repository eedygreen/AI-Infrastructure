"""
run_cosine_training.py
----------------------
Trains the conditional diffusion model with the cosine noise schedule, using the
same settings as 02_diffusion_training.ipynb (batch 128, lr 1e-4, T=200), except
for the number of epochs. Checkpoints are saved as diffusion_unet_cosine_epoch*.pt
so the linear-schedule checkpoints are never overwritten.

Usage (from the project root):
    python run_cosine_training.py --epochs 10
"""

import argparse

import torch

from data_utils.dataloader import get_mnist_loaders
from model.diffusion import ConditionalUNet
from training.train_diffusion import train_diffusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, _ = get_mnist_loaders(batch_size=128)
    model = ConditionalUNet(num_classes=10).to(device)
    train_diffusion(
        model,
        train_loader,
        device,
        num_classes=10,
        timesteps=200,
        epochs=args.epochs,
        lr=1e-4,
        schedule="cosine",
        name="diffusion_unet_cosine",
    )


if __name__ == "__main__":
    main()
