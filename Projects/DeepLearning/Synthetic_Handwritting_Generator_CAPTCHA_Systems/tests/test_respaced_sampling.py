"""Checks for respaced sampling in training/train_diffusion.py."""

import pytest
import torch

from model.diffusion import ConditionalUNet
from training.train_diffusion import sample_images, sample_images_respaced

T = 6
LABELS = torch.tensor([0, 1, 2])


def _model():
    torch.manual_seed(0)
    return ConditionalUNet(num_classes=10).eval()


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_full_step_count_matches_standard_sampler(schedule):
    model = _model()
    torch.manual_seed(1)
    a, _ = sample_images(model, "cpu", num_samples=3, timesteps=T, class_labels=LABELS, schedule=schedule)
    torch.manual_seed(1)
    b, _ = sample_images_respaced(
        model, "cpu", steps=T, num_samples=3, class_labels=LABELS, schedule=schedule, train_timesteps=T
    )
    assert torch.allclose(a, b, atol=1e-5)


def test_fewer_steps_gives_valid_output():
    model = _model()
    out, labels = sample_images_respaced(
        model, "cpu", steps=3, num_samples=3, class_labels=LABELS, train_timesteps=T
    )
    assert out.shape == (3, 1, 28, 28) and torch.isfinite(out).all()
    assert torch.equal(labels, LABELS)


@pytest.mark.parametrize("steps", [0, T + 1])
def test_invalid_step_count_is_rejected(steps):
    with pytest.raises(ValueError):
        sample_images_respaced(_model(), "cpu", steps=steps, num_samples=3, class_labels=LABELS, train_timesteps=T)
