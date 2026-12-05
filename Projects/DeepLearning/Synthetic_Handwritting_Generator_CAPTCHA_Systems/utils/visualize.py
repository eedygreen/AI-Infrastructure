"""
visualize.py
------------
Utility functions for displaying batches of images.
"""

import matplotlib.pyplot as plt
import torch

def show_batch(images, labels, n=16):
    """
    Visualizes a batch of MNIST images with labels.
    """
    images = images[:n]
    labels = labels[:n]
    grid_size = int(n ** 0.5)
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size * 0.9, grid_size * 0.9))
    font_size = 10 if grid_size <=5 else 7
    for i, ax in enumerate(axes.flatten()):
        ax.imshow(images[i].squeeze().cpu().numpy(), cmap="gray")
        ax.set_title(f"Label: {labels[i].item()}", fontsize=font_size, pad=3)
        ax.axis("off")
    plt.tight_layout()
    plt.show()