"""Checks that the Phase 3 training functions work (tasks/004)."""

import math
import re

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import training.train_cgan as tc
import training.train_diffusion as td
from model.cgan import Discriminator, Generator
from model.diffusion import ConditionalUNet


def _loader(n=8, batch_size=4):
    data = TensorDataset(torch.rand(n, 1, 28, 28) * 2 - 1, torch.randint(0, 10, (n,)))
    return DataLoader(data, batch_size=batch_size)


def _snapshot(model):
    return [p.detach().clone() for p in model.parameters()]


def _changed(model, before):
    return any(not torch.equal(p, b) for p, b in zip(model.parameters(), before))


# ---------------------------------------------------------------- cGAN

def test_train_cgan_updates_both_networks_with_finite_losses(capsys, monkeypatch):
    monkeypatch.setattr(tc, "save_checkpoint", lambda *a, **kw: None)
    g, d = Generator(), Discriminator()
    g_before, d_before = _snapshot(g), _snapshot(d)

    tc.train_cgan(
        g, d, _loader(),
        torch.optim.Adam(g.parameters(), 2e-4), torch.optim.Adam(d.parameters(), 2e-4),
        nn.BCELoss(), "cpu", z_dim=100, num_classes=10, epochs=2,
    )

    assert _changed(g, g_before) and _changed(d, d_before)
    lines = re.findall(r"D loss: ([\d.nainf]+) \| G loss: ([\d.nainf]+)", capsys.readouterr().out)
    assert len(lines) == 2
    assert all(math.isfinite(float(x)) for pair in lines for x in pair)


def test_train_cgan_checkpoints_every_10_epochs(monkeypatch):
    saved = []
    monkeypatch.setattr(
        tc, "save_checkpoint", lambda model, opt, epoch, loss, name: saved.append((name, epoch))
    )
    g, d = Generator(), Discriminator()
    tc.train_cgan(
        g, d, _loader(4, 4),
        torch.optim.Adam(g.parameters()), torch.optim.Adam(d.parameters()),
        nn.BCELoss(), "cpu", z_dim=100, num_classes=10, epochs=20,
    )
    assert saved == [
        ("cgan_generator", 10), ("cgan_discriminator", 10),
        ("cgan_generator", 20), ("cgan_discriminator", 20),
    ]


# ----------------------------------------------------------- diffusion

def test_linear_beta_schedule():
    betas = td.linear_beta_schedule(200)
    assert betas.shape == (200,)
    assert betas[0] == pytest.approx(1e-4) and betas[-1] == pytest.approx(0.02)
    assert torch.all(betas[1:] > betas[:-1])
    alpha_bar = torch.cumprod(1 - betas, 0)
    assert torch.all(alpha_bar[1:] < alpha_bar[:-1]) and 0 < alpha_bar[-1] < 1


def test_train_diffusion_updates_weights_and_saves_checkpoints(monkeypatch):
    saved = []
    monkeypatch.setattr(
        td, "save_checkpoint",
        lambda model, opt, epoch=None, loss=None, name="model": saved.append((name, epoch)),
    )
    model = ConditionalUNet(base_channels=8, time_dim=32)
    before = _snapshot(model)

    td.train_diffusion(model, _loader(), "cpu", num_classes=10, timesteps=20, epochs=5, lr=1e-3)

    assert _changed(model, before)
    assert saved == [("diffusion_unet", 5), ("diffusion_unet", "final")]


class _ZeroNoise(nn.Module):
    """Stub denoiser that predicts zeros and records what it was fed."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, x, t, y):
        self.calls.append((x.detach().clone(), t.clone(), y.clone()))
        return x * 0 + self.w


def test_train_diffusion_regresses_standard_normal_noise(monkeypatch, capsys):
    monkeypatch.setattr(td, "save_checkpoint", lambda *a, **kw: None)
    torch.manual_seed(0)
    model = _ZeroNoise()
    loader = _loader(n=256, batch_size=256)

    td.train_diffusion(model, loader, "cpu", num_classes=10, timesteps=50, epochs=1, lr=1e-3)

    noisy, t, _ = model.calls[0]
    assert noisy.shape == (256, 1, 28, 28) and t.min() >= 0 and t.max() < 50
    # Predicting zeros against N(0, 1) noise gives an MSE of about 1.
    loss = float(re.search(r"Loss: ([\d.]+)", capsys.readouterr().out).group(1))
    assert loss == pytest.approx(1.0, abs=0.1)


def test_sample_images_shape_range_and_labels():
    torch.manual_seed(0)
    model = ConditionalUNet(base_channels=8, time_dim=32).eval()

    imgs, labels = td.sample_images(model, "cpu", num_samples=12, timesteps=10)
    assert imgs.shape == (12, 1, 28, 28) and torch.isfinite(imgs).all()
    assert labels.tolist() == [i % 10 for i in range(12)]

    wanted = torch.tensor([3, 3, 7])
    _, labels = td.sample_images(model, "cpu", num_samples=3, timesteps=10, class_labels=wanted)
    assert torch.equal(labels, wanted)


def test_sample_images_reverse_process_runs_every_timestep_in_order():
    model = _ZeroNoise()
    td.sample_images(model, "cpu", num_samples=2, timesteps=7)
    assert [c[1][0].item() for c in model.calls] == [6, 5, 4, 3, 2, 1, 0]
