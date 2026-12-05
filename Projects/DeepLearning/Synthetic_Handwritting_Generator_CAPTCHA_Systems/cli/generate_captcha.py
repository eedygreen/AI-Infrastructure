"""
Draw a CAPTCHA image of a 4-digit code, written in handwritten digits.

Give it a code such as 4827. The tool generates one handwritten image per digit with the
conditional diffusion model, places the four images side by side, and saves the result as a PNG.
Every run draws new handwriting; use --seed to repeat a result.

It needs a trained diffusion checkpoint (default ../checkpoints/diffusion_unet_epochfinal.pt, the
model trained with the linear noise schedule). Generating one image takes 200 denoising steps,
so expect a few seconds to a minute on a CPU.

Run it from the project root:

    python -m cli.generate_captcha 4827
    python -m cli.generate_captcha 4827 --out my_captcha.png --seed 1 --scale 6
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


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m cli.generate_captcha",
        description="Generate a handwritten CAPTCHA image for a 4-digit code and save it as a PNG.",
    )
    parser.add_argument("digits", help=f"the code to draw: exactly {NUM_DIGITS} digits, for example 4827")
    parser.add_argument(
        "--checkpoint", default=DEFAULT_CHECKPOINT,
        help=f"trained diffusion model to use (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument("--out", default="captcha.png", help="where to save the image (default: captcha.png)")
    parser.add_argument("--seed", type=int, default=None, help="random seed; the same seed gives the same image")
    parser.add_argument("--scale", type=int, default=4, help="enlarge the saved image by this whole-number factor (default: 4)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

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
