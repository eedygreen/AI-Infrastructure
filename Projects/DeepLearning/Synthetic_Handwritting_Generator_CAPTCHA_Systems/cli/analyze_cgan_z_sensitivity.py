"""
Check whether the cGAN's output depends on its random noise.

A healthy conditional GAN draws a different image of the same digit every time it gets new noise.
A collapsed one ignores the noise and draws the same image per digit. This tool compares an
untrained generator with every saved checkpoint (cgan_generator_epoch*.pt in ../checkpoints) so you
can see whether the noise still matters, and from which epoch it stops mattering.

For each checkpoint it reports:

  spread               how much the 250 images of one digit differ from each other, averaged over
                       digits. Real MNIST scores about 0.30; 0 means every image is identical.
  z_effect             average pixel change when only the noise changes.
  label_effect         average pixel change when only the digit label changes.
  z_over_label         z_effect / label_effect. Near 1: the noise matters about as much as the
                       label. Near 0: the noise is ignored.
  z_x5_change          pixel change when the noise is made 5x larger (0 means it is ignored).
  layer1_z_over_label  how strong the noise is compared with the label at the first layer.

Output: a table in the terminal, plus results/cgan_z_sensitivity.json and .png
(add "_legacy" to the file names with --arch legacy). Nothing is trained.

Run it from the project root:

    python -m cli.analyze_cgan_z_sensitivity                # the current cGAN
    python -m cli.analyze_cgan_z_sensitivity --arch legacy  # the earlier collapsed cGAN
    python -m cli.analyze_cgan_z_sensitivity --fid          # also compute FID of the last checkpoint
"""

import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model.cgan import Generator, LegacyGenerator

CKPT_DIR = "../checkpoints"
RESULTS = "results"
NUM_CLASSES, Z_DIM, N_PER_CLASS = 10, 100, 250


def _labels(n_per_class=N_PER_CLASS):
    return torch.arange(NUM_CLASSES).repeat_interleave(n_per_class)


@torch.no_grad()
def analyze_generator(gen, n_per_class=N_PER_CLASS, seed=0):
    """Return the z-sensitivity metrics for one generator (evaluated in eval mode)."""
    gen = gen.eval()
    g = torch.Generator().manual_seed(seed)
    labels = _labels(n_per_class)
    n = len(labels)
    z1, z2 = torch.randn(n, Z_DIM, generator=g), torch.randn(n, Z_DIM, generator=g)
    shifted = (labels + 1) % NUM_CLASSES

    imgs = gen(z1, labels)
    spread = torch.stack(
        [imgs[labels == c].flatten(1).std(0).mean() for c in range(NUM_CLASSES)]
    ).mean()
    z_effect = (imgs - gen(z2, labels)).abs().mean()
    label_effect = (imgs - gen(z1, shifted)).abs().mean()
    z_x5 = (gen(5 * z1, labels) - imgs).abs().mean()

    # first Linear: columns are [z (Z_DIM) | label vector]
    if isinstance(gen, Generator):
        w = gen.fc1[0].weight
        label_vec = torch.nn.functional.one_hot(labels, NUM_CLASSES).float()
    else:
        w = gen.model[0].weight
        label_vec = gen.label_emb.weight[labels]
    from_z = (z1 @ w[:, :Z_DIM].T).std(0).mean()
    from_label = (label_vec @ w[:, Z_DIM:].T).std(0).mean()

    return {
        "spread": spread.item(),
        "z_effect": z_effect.item(),
        "label_effect": label_effect.item(),
        "z_over_label": (z_effect / label_effect).item(),
        "z_x5_change": z_x5.item(),
        "layer1_z_over_label": (from_z / from_label).item(),
    }


CHECKPOINT_NAME = re.compile(r"epoch(\d+|final)\.pt$")


def list_checkpoints(directory, prefix):
    """Checkpoints named <prefix>_epoch<N>.pt or <prefix>_epochfinal.pt, in training order.

    Other files that merely start with the same prefix (for example a manual backup such as
    ..._epochfinal_before_retraining.pt) are ignored.
    """
    paths = glob.glob(os.path.join(directory, f"{prefix}_epoch*.pt"))
    return sorted((p for p in paths if CHECKPOINT_NAME.search(p)), key=checkpoint_order)


def checkpoint_order(path):
    """Sort key: epoch number, with the 'final' checkpoint last."""
    m = re.search(r"epoch(\w+)\.pt$", path)
    tag = m.group(1)
    return (1, 0) if tag == "final" else (0, int(tag))


def checkpoint_label(path):
    return re.search(r"epoch(\w+)\.pt$", path).group(1)


def load_generator(path, arch="current"):
    cls = LegacyGenerator if arch == "legacy" else Generator
    gen = cls(z_dim=Z_DIM, num_classes=NUM_CLASSES)
    gen.load_state_dict(torch.load(path, map_location="cpu")["model_state"])
    return gen


def real_spread():
    from torchvision import datasets, transforms

    mnist = datasets.MNIST(
        "../data", train=False, download=True,
        transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]),
    )
    return torch.stack([
        torch.stack([mnist[i][0].flatten() for i in (mnist.targets == c).nonzero(as_tuple=True)[0][:N_PER_CLASS].tolist()]).std(0).mean()
        for c in range(NUM_CLASSES)
    ]).mean().item()


def fid_of(gen, seed=0):
    """FID of 2,500 generated images (250 per digit) against real MNIST, as in 03_evaluation.ipynb."""
    from cli.evaluate_diffusion_variants import FidScorer, real_subset

    torch.manual_seed(seed)
    labels = _labels()
    with torch.no_grad():
        fake = gen.eval()(torch.randn(len(labels), Z_DIM), labels)
    return FidScorer(real_subset(), "cpu").score(fake)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m cli.analyze_cgan_z_sensitivity",
        description="Check whether the cGAN's output changes when its random noise changes, "
        "for every saved checkpoint. Nothing is trained.",
    )
    parser.add_argument(
        "--arch", choices=["current", "legacy"], default="current",
        help="which cGAN to analyse: 'current' reads cgan_generator_*.pt, 'legacy' reads "
        "cgan_legacy_generator_*.pt (default: current)",
    )
    parser.add_argument(
        "--fid", action="store_true",
        help="also compute FID for the last checkpoint (2,500 images; takes several minutes on a CPU)",
    )
    parser.add_argument("--checkpoint-dir", default=CKPT_DIR, help=f"folder with the checkpoints (default: {CKPT_DIR})")
    parser.add_argument("--results-dir", default=RESULTS, help=f"folder for the JSON and PNG output (default: {RESULTS})")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    legacy = args.arch == "legacy"
    prefix = "cgan_legacy_generator" if legacy else "cgan_generator"
    suffix = "_legacy" if legacy else ""

    paths = list_checkpoints(args.checkpoint_dir, prefix)
    if not paths:
        raise SystemExit(f"No {prefix}_epoch*.pt checkpoints found in {args.checkpoint_dir}")
    torch.manual_seed(0)
    init_gen = (LegacyGenerator if legacy else Generator)(z_dim=Z_DIM, num_classes=NUM_CLASSES)
    results = {"untrained (init)": analyze_generator(init_gen)}
    for p in paths:
        results[f"epoch {checkpoint_label(p)}"] = analyze_generator(load_generator(p, args.arch))
    if args.fid:
        last = load_generator(paths[-1], args.arch)
        results[f"epoch {checkpoint_label(paths[-1])}"]["fid"] = fid_of(last)
        print(f"FID of {os.path.basename(paths[-1])}: {results[f'epoch {checkpoint_label(paths[-1])}']['fid']:.2f}")
    reference = real_spread()

    cols = ["spread", "z_effect", "label_effect", "z_over_label", "z_x5_change", "layer1_z_over_label"]
    print(f"real MNIST within-class spread: {reference:.3f}\n")
    print(f"{'checkpoint':<18}" + "".join(f"{c:>20}" for c in cols))
    for name, r in results.items():
        print(f"{name:<18}" + "".join(f"{r[c]:>20.4f}" for c in cols))

    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, f"cgan_z_sensitivity{suffix}.json"), "w") as f:
        json.dump({"real_spread": reference, "checkpoints": results}, f, indent=2)

    names = list(results)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in zip(
        axes,
        ["spread", "z_over_label", "layer1_z_over_label"],
        ["Within-class spread (real: %.2f)" % reference, "z effect / label effect on output", "Layer-1 signal: z / label"],
    ):
        ax.plot(names, [results[n][key] for n in names], marker="o")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.3)
    axes[0].axhline(reference, color="gray", linestyle="--")
    fig.tight_layout()
    fig.savefig(os.path.join(args.results_dir, f"cgan_z_sensitivity{suffix}.png"), dpi=150)
    print(f"\nSaved {args.results_dir}/cgan_z_sensitivity{suffix}.json and .png")


if __name__ == "__main__":
    main()
