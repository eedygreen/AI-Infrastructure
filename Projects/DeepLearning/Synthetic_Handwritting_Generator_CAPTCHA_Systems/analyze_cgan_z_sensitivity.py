"""
analyze_cgan_z_sensitivity.py
-----------------------------
Does the cGAN generator's output depend on its noise vector z? Compares every saved
generator checkpoint (and an untrained generator for reference) on:

  within-class spread   mean per-pixel std over 250 samples of one digit, averaged over digits
                        (real MNIST: about 0.30; 0 = every sample identical)
  z effect              mean |G(z1, y) - G(z2, y)|: change in the image when only z changes
  label effect          mean |G(z, y1) - G(z, y2)|: change in the image when only the label changes
  z / label             z effect divided by label effect (near 0 = z is ignored)
  z x5 change           mean |G(5z, y) - G(z, y)|: change when z is made 5x larger
  layer-1 z / label     std of the first layer's input contributed by z divided by that from the label

Usage (from the project root):
    python analyze_cgan_z_sensitivity.py                 # current cGAN (cgan_generator_*.pt)
    python analyze_cgan_z_sensitivity.py --arch legacy   # original collapsed cGAN (cgan_legacy_generator_*.pt)
    python analyze_cgan_z_sensitivity.py --fid           # also compute FID (2,500 images)
Writes results/cgan_z_sensitivity[_legacy].json and .png.
"""

import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import argparse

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
    from evaluate_diffusion_variants import FidScorer, real_subset

    torch.manual_seed(seed)
    labels = _labels()
    with torch.no_grad():
        fake = gen.eval()(torch.randn(len(labels), Z_DIM), labels)
    return FidScorer(real_subset(), "cpu").score(fake)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["current", "legacy"], default="current")
    parser.add_argument("--fid", action="store_true", help="also compute FID for the last checkpoint")
    args = parser.parse_args()
    legacy = args.arch == "legacy"
    prefix = "cgan_legacy_generator" if legacy else "cgan_generator"
    suffix = "_legacy" if legacy else ""

    paths = sorted(glob.glob(os.path.join(CKPT_DIR, f"{prefix}_epoch*.pt")), key=checkpoint_order)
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

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"cgan_z_sensitivity{suffix}.json"), "w") as f:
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
    fig.savefig(os.path.join(RESULTS, f"cgan_z_sensitivity{suffix}.png"), dpi=150)
    print(f"\nSaved {RESULTS}/cgan_z_sensitivity{suffix}.json and .png")


if __name__ == "__main__":
    main()
