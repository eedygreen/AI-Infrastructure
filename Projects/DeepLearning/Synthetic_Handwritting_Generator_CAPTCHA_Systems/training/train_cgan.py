"""
train_cgan.py
-------------
Reusable training function for cGAN experiments.
"""

import torch
import torch.nn.functional as F
from utils.checkpoint import save_checkpoint


def train_cgan(
    generator,
    discriminator,
    dataloader,
    optimizer_G,
    optimizer_D,
    criterion,
    device,
    z_dim,
    num_classes,
    epochs=50,
    diversity_weight=0.0,
    diversity_target=0.53,
    g_name="cgan_generator",
    d_name="cgan_discriminator",
):
    """
    diversity_weight > 0 adds a penalty to the generator loss when two images of the same
    digit, made from different noise, are more alike than real digits are (cosine similarity of
    pixels scaled to [0, 1]; real same-digit pairs average about 0.53, a collapsed generator ~1).
    """
    generator.train()
    discriminator.train()

    for epoch in range(epochs):
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            batch_size = imgs.size(0)

            valid = torch.ones(batch_size, 1).to(device)
            fake = torch.zeros(batch_size, 1).to(device)

            # Train Generator
            optimizer_G.zero_grad()
            z = torch.randn(batch_size, z_dim).to(device)
            gen_labels = torch.randint(0, num_classes, (batch_size,), device=device)
            gen_imgs = generator(z, gen_labels)
            g_loss = criterion(discriminator(gen_imgs, gen_labels), valid)
            total_g_loss = g_loss
            if diversity_weight > 0:
                gen_imgs2 = generator(torch.randn(batch_size, z_dim).to(device), gen_labels)
                cos = F.cosine_similarity(
                    ((gen_imgs + 1) / 2).flatten(1), ((gen_imgs2 + 1) / 2).flatten(1), dim=1
                ).mean()
                total_g_loss = g_loss + diversity_weight * torch.relu(cos - diversity_target)
            total_g_loss.backward()
            optimizer_G.step()

            # Train Discriminator
            optimizer_D.zero_grad()
            real_loss = criterion(discriminator(imgs, labels), valid)
            fake_loss = criterion(discriminator(gen_imgs.detach(), gen_labels), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

        extra = f" | cos: {cos.item():.3f}" if diversity_weight > 0 else ""
        print(
            f"[Epoch {epoch+1}/{epochs}] D loss: {d_loss.item():.4f} | G loss: {g_loss.item():.4f}{extra}"
        )

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                generator, optimizer_G, epoch + 1, g_loss.item(), name=g_name
            )
            save_checkpoint(
                discriminator,
                optimizer_D,
                epoch + 1,
                d_loss.item(),
                name=d_name,
            )
