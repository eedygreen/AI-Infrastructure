"""
Train the conditional diffusion model with the cosine noise schedule.

The cosine schedule adds noise more gradually than the default linear one, and in our tests it
reached a better FID after the same number of epochs. This is the command-line counterpart of
02_diffusion_training.ipynb with the schedule switched to cosine.

Checkpoints go to ../checkpoints as diffusion_unet_cosine_epoch*.pt (every 5 epochs, plus a
final one), so the linear-schedule checkpoints are not touched. To sample from them, pass the
same schedule name to the sampling functions in training/train_diffusion.py.

Training is slow on a CPU (about 11 minutes per epoch on 20 cores). Run it from the project root:

    python -m cli.run_cosine_training                # 10 epochs
    python -m cli.run_cosine_training --epochs 40
"""

import argparse

import torch

from data_utils.dataloader import get_mnist_loaders
from model.diffusion import ConditionalUNet
from training.train_diffusion import train_diffusion

NUM_CLASSES = 10


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m cli.run_cosine_training",
        description="Train the diffusion model with the cosine noise schedule and save "
        "checkpoints to ../checkpoints as diffusion_unet_cosine_epoch*.pt.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="number of passes over MNIST (default: 10)")
    parser.add_argument("--timesteps", type=int, default=200, help="noising steps the model is trained on (default: 200)")
    parser.add_argument("--batch-size", type=int, default=128, help="images per training step (default: 128)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate (default: 0.0001)")
    parser.add_argument("--seed", type=int, default=0, help="random seed, for repeatable runs (default: 0)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")
    train_loader, _ = get_mnist_loaders(batch_size=args.batch_size)
    model = ConditionalUNet(num_classes=NUM_CLASSES).to(device)
    train_diffusion(
        model,
        train_loader,
        device,
        num_classes=NUM_CLASSES,
        timesteps=args.timesteps,
        epochs=args.epochs,
        lr=args.lr,
        schedule="cosine",
        name="diffusion_unet_cosine",
    )


if __name__ == "__main__":
    main()
