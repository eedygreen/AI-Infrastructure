"""
generate_captcha.py
-------------------
Builds a multi-digit CAPTCHA image from a digit string using the conditional
diffusion model (the best-performing model in 03_evaluation.ipynb).

Usage (from the project root):
    python generate_captcha.py 4827
    python generate_captcha.py 4827 --out captcha.png --seed 1
"""

import argparse

import numpy as np
import torch
from PIL import Image

from model.diffusion import ConditionalUNet
from training.train_diffusion import sample_images
from utils.checkpoint import load_checkpoint

NUM_DIGITS = 4
DEFAULT_CHECKPOINT = "../checkpoints/diffusion_unet_epochfinal.pt"


def parse_digits(text, length=NUM_DIGITS):
    """Return the string as a list of ints, or raise ValueError if it is not `length` digits."""
    if len(text) != length or not text.isdigit() or not text.isascii():
        raise ValueError(f"Expected exactly {length} digits (0-9), got {text!r}")
    return [int(c) for c in text]


def build_captcha(model, device, digits, gap=4, timesteps=200):
    """
    Generate one diffusion sample per digit and place them side by side.

    Returns a uint8 array of shape (28, 28 * len(digits) + gap * (len(digits) - 1)).
    """
    labels = torch.tensor(digits, dtype=torch.long)
    imgs, _ = sample_images(
        model,
        device,
        num_samples=len(digits),
        class_labels=labels,
        timesteps=timesteps,
    )
    # Model output is roughly in [-1, 1]; map to 0-255 grayscale.
    imgs = ((imgs.clamp(-1, 1) + 1) / 2 * 255).round().byte().cpu().squeeze(1).numpy()

    spacer = np.zeros((imgs.shape[1], gap), dtype=np.uint8)
    parts = []
    for i, img in enumerate(imgs):
        if i > 0:
            parts.append(spacer)
        parts.append(img)
    return np.concatenate(parts, axis=1)


def main():
    parser = argparse.ArgumentParser(description="Generate a multi-digit CAPTCHA image.")
    parser.add_argument("digits", help=f"{NUM_DIGITS}-digit string, e.g. 4827")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", default="captcha.png")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scale", type=int, default=4, help="integer upscaling of the saved image")
    args = parser.parse_args()

    try:
        digits = parse_digits(args.digits)
    except ValueError as err:
        parser.error(str(err))

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ConditionalUNet(num_classes=10).to(device)
    load_checkpoint(model, path=args.checkpoint, map_location=device)
    model.eval()

    image = Image.fromarray(build_captcha(model, device, digits))
    if args.scale > 1:
        image = image.resize((image.width * args.scale, image.height * args.scale), Image.NEAREST)
    image.save(args.out)
    print(f"Saved CAPTCHA for {args.digits} to {args.out}")


if __name__ == "__main__":
    main()
