"""Regression tests for the logger path and cGAN checkpoint saving."""

import importlib
import os

import torch
from torch.utils.data import DataLoader, TensorDataset


def test_logger_imports_from_any_cwd_and_writes_inside_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import app_logging.logs as logs

    logs = importlib.reload(logs)
    log_file = logs._log_dir / f"{logs._project_dir.name}_{__import__('datetime').datetime.now():%Y%m%d}.log"
    logs.logger.info("test message")
    assert log_file.exists()
    assert log_file.parent == logs._project_dir / "logs"
    assert not (tmp_path / "logs").exists()


def test_train_cgan_saves_separate_generator_and_discriminator(monkeypatch):
    import training.train_cgan as tc
    from model.cgan import Discriminator, Generator

    saved = []
    monkeypatch.setattr(tc, "save_checkpoint", lambda model, *a, **kw: saved.append((model, kw["name"])))

    data = TensorDataset(torch.randn(8, 1, 28, 28), torch.randint(0, 10, (8,)))
    g, d = Generator(), Discriminator()
    tc.train_cgan(
        g, d, DataLoader(data, batch_size=4),
        torch.optim.Adam(g.parameters()), torch.optim.Adam(d.parameters()),
        torch.nn.BCELoss(), "cpu", z_dim=100, num_classes=10, epochs=10,
    )

    assert [name for _, name in saved] == ["cgan_generator", "cgan_discriminator"]
    assert saved[0][0] is g and saved[1][0] is d
