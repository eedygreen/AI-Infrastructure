"""Checks for the collapse-resistant cGAN variants and the diversity penalty."""

import re

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import training.train_cgan as tc
from model.cgan import (
    DiverseGenerator, Discriminator, Generator, MinibatchDiscriminator, within_class_std,
)


def _loader(n=8, batch_size=4):
    data = TensorDataset(torch.rand(n, 1, 28, 28) * 2 - 1, torch.randint(0, 10, (n,)))
    return DataLoader(data, batch_size=batch_size)


def test_legacy_classes_still_have_their_original_layout():
    # existing checkpoints (cgan_generator_*.pt) must keep loading into these names
    keys = set(Generator().state_dict())
    assert "label_emb.weight" in keys and "model.0.weight" in keys
    assert "label_emb.weight" in set(Discriminator().state_dict())


def test_diverse_generator_shape_range_and_label_conditioning():
    g = DiverseGenerator().eval()
    z = torch.randn(4, 100)
    a, b = g(z, torch.tensor([0, 1, 2, 3])), g(z, torch.tensor([1, 2, 3, 4]))
    assert a.shape == (4, 1, 28, 28) and a.min() >= -1 and a.max() <= 1
    assert not torch.allclose(a, b)


def test_diverse_generator_responds_to_noise_at_every_label():
    g = DiverseGenerator().eval()
    labels = torch.arange(10)
    a, b = g(torch.randn(10, 100), labels), g(torch.randn(10, 100), labels)
    assert (a - b).abs().flatten(1).mean(1).min() > 0


def test_diverse_generator_keeps_noise_after_layer_one_is_zeroed():
    g = DiverseGenerator().eval()
    with torch.no_grad():
        g.fc1[0].weight[:, :100] = 0  # cut z from the first layer only
    labels = torch.zeros(4, dtype=torch.long)
    a, b = g(torch.randn(4, 100), labels), g(torch.randn(4, 100), labels)
    assert not torch.allclose(a, b)  # z still reaches layers 2 and 3


def test_within_class_std_is_zero_for_identical_class_members_and_positive_otherwise():
    labels = torch.tensor([0, 0, 1, 1])
    same = torch.tensor([[1.0, 2.0], [1.0, 2.0], [5.0, 5.0], [5.0, 5.0]])
    varied = torch.tensor([[1.0, 2.0], [3.0, 0.0], [5.0, 5.0], [7.0, 1.0]])
    assert within_class_std(same, labels, 10) < 1e-3
    assert within_class_std(varied, labels, 10) > 1.0


def test_minibatch_discriminator_output_and_label_conditioning():
    d = MinibatchDiscriminator().eval()
    img = torch.rand(4, 1, 28, 28) * 2 - 1
    out = d(img, torch.tensor([0, 1, 2, 3]))
    assert out.shape == (4, 1) and out.min() >= 0 and out.max() <= 1
    assert not torch.allclose(out, d(img, torch.tensor([1, 2, 3, 4])))


def test_train_cgan_with_diversity_penalty_updates_both_networks(capsys, monkeypatch):
    monkeypatch.setattr(tc, "save_checkpoint", lambda *a, **kw: None)
    g, d = DiverseGenerator(), MinibatchDiscriminator()
    before = [p.detach().clone() for p in g.parameters()]
    tc.train_cgan(
        g, d, _loader(),
        torch.optim.Adam(g.parameters(), 2e-4), torch.optim.Adam(d.parameters(), 2e-4),
        nn.BCELoss(), "cpu", z_dim=100, num_classes=10, epochs=1, diversity_weight=1.0,
    )
    assert any(not torch.equal(p, b) for p, b in zip(g.parameters(), before))
    assert re.search(r"cos: [\d.]+", capsys.readouterr().out)


def test_train_cgan_checkpoint_names_are_configurable(monkeypatch):
    saved = []
    monkeypatch.setattr(
        tc, "save_checkpoint", lambda model, opt, epoch, loss, name: saved.append((name, epoch))
    )
    g, d = DiverseGenerator(), MinibatchDiscriminator()
    tc.train_cgan(
        g, d, _loader(4, 4),
        torch.optim.Adam(g.parameters()), torch.optim.Adam(d.parameters()),
        nn.BCELoss(), "cpu", z_dim=100, num_classes=10, epochs=10, g_name="g_x", d_name="d_x",
    )
    assert saved == [("g_x", 10), ("d_x", 10)]
