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
    python analyze_cgan_z_sensitivity.py
Writes results/cgan_z_sensitivity.json and results/cgan_z_sensitivity.png.
"""

import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model.cgan import Generator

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

    w = gen.model[0].weight  # first Linear: columns are [z (Z_DIM) | label embedding]
    emb = gen.label_emb.weight
    from_z = (z1 @ w[:, :Z_DIM].T).std(0).mean()
    from_label = (emb[labels] @ w[:, Z_DIM:].T).std(0).mean()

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


def load_generator(path):
    gen = Generator(z_dim=Z_DIM, num_classes=NUM_CLASSES)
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


def main():
    paths = sorted(glob.glob(os.path.join(CKPT_DIR, "cgan_generator_epoch*.pt")), key=checkpoint_order)
    torch.manual_seed(0)
    results = {"untrained (init)": analyze_generator(Generator(z_dim=Z_DIM, num_classes=NUM_CLASSES))}
    for p in paths:
        results[f"epoch {checkpoint_label(p)}"] = analyze_generator(load_generator(p))
    reference = real_spread()

    cols = ["spread", "z_effect", "label_effect", "z_over_label", "z_x5_change", "layer1_z_over_label"]
    print(f"real MNIST within-class spread: {reference:.3f}\n")
    print(f"{'checkpoint':<18}" + "".join(f"{c:>20}" for c in cols))
    for name, r in results.items():
        print(f"{name:<18}" + "".join(f"{r[c]:>20.4f}" for c in cols))

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "cgan_z_sensitivity.json"), "w") as f:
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
    fig.savefig(os.path.join(RESULTS, "cgan_z_sensitivity.png"), dpi=150)
    print(f"\nSaved {RESULTS}/cgan_z_sensitivity.json and .png")


if __name__ == "__main__":
    main()
