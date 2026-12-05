"""
train_diffusion.py
------------------
Defines training loop and sampling utilities for the Conditional Diffusion Model.
"""

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from utils.checkpoint import save_checkpoint
from tqdm import tqdm


def linear_beta_schedule(timesteps):
    beta_start, beta_end = 1e-4, 0.02
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    """Cosine schedule (Nichol & Dhariwal, 2021): alpha_bar follows a squared cosine curve."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-4, 0.999).float()


def get_beta_schedule(schedule, timesteps):
    if schedule == "linear":
        return linear_beta_schedule(timesteps)
    if schedule == "cosine":
        return cosine_beta_schedule(timesteps)
    raise ValueError(f"Unknown schedule {schedule!r}; use 'linear' or 'cosine'")


@torch.no_grad()
def sample_images(
    model,
    device,
    num_samples=16,
    num_classes=10,
    img_size=(1, 28, 28),
    timesteps=200,
    class_labels=None,
    schedule="linear",
):
    betas = get_beta_schedule(schedule, timesteps).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, 0)

    imgs = torch.randn(num_samples, *img_size).to(device)

    if class_labels is None:
        labels = torch.tensor(
            [i % num_classes for i in range(num_samples)], device=device
        )
    else:
        labels = class_labels.to(device)

    for t in reversed(range(timesteps)):
        t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
        pred_noise = model(imgs, t_tensor, labels)
        alpha = alphas[t]
        alpha_bar = alphas_cumprod[t]
        noise = torch.randn_like(imgs) if t > 0 else torch.zeros_like(imgs)
        imgs = (1 / torch.sqrt(alpha)) * (
            imgs - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * pred_noise
        ) + torch.sqrt(betas[t]) * noise

    return imgs, labels


@torch.no_grad()
def sample_images_respaced(
    model,
    device,
    steps,
    num_samples=16,
    img_size=(1, 28, 28),
    class_labels=None,
    schedule="linear",
    train_timesteps=200,
):
    """
    Sample with fewer reverse steps than the model was trained with.

    The model was trained on `train_timesteps` noise levels. This visits an evenly spaced
    subset of `steps` of them and rebuilds the betas for that subset from the training
    alpha_bar values (respaced DDPM sampling). With steps == train_timesteps it matches
    sample_images exactly.
    """
    if not 1 <= steps <= train_timesteps:
        raise ValueError(f"steps must be in [1, {train_timesteps}], got {steps}")
    betas = get_beta_schedule(schedule, train_timesteps).to(device)
    alphas_cumprod = torch.cumprod(1.0 - betas, 0)
    use_t = torch.linspace(0, train_timesteps - 1, steps).round().long().tolist()

    imgs = torch.randn(num_samples, *img_size).to(device)
    labels = class_labels.to(device)

    for i in reversed(range(len(use_t))):
        t = use_t[i]
        alpha_bar = alphas_cumprod[t]
        alpha_bar_prev = alphas_cumprod[use_t[i - 1]] if i > 0 else torch.tensor(1.0, device=device)
        alpha = alpha_bar / alpha_bar_prev
        beta = 1.0 - alpha
        t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
        pred_noise = model(imgs, t_tensor, labels)
        noise = torch.randn_like(imgs) if i > 0 else torch.zeros_like(imgs)
        imgs = (1 / torch.sqrt(alpha)) * (
            imgs - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * pred_noise
        ) + torch.sqrt(beta) * noise

    return imgs, labels


def train_diffusion(
    model,
    dataloader,
    device,
    num_classes,
    timesteps=200,
    epochs=20,
    lr=1e-4,
    schedule="linear",
    name="diffusion_unet",
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    betas = get_beta_schedule(schedule, timesteps).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, 0)

    for epoch in range(epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            t = torch.randint(0, timesteps, (imgs.size(0),), device=device).long()
            noise = torch.randn_like(imgs)
            sqrt_alpha_bar = torch.sqrt(alphas_cumprod[t])[:, None, None, None]
            sqrt_one_minus_alpha_bar = torch.sqrt(1 - alphas_cumprod[t])[
                :, None, None, None
            ]
            noisy_imgs = sqrt_alpha_bar * imgs + sqrt_one_minus_alpha_bar * noise

            pred_noise = model(noisy_imgs, t, labels)
            loss = F.mse_loss(pred_noise, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1} completed. Loss: {loss.item():.4f}")

        if (epoch + 1) % 5 == 0:
            save_checkpoint(
                model, optimizer, epoch + 1, loss.item(), name=name
            )

    save_checkpoint(model, optimizer, name=name, epoch="final")
