"""Checks for the noise schedules in training/train_diffusion.py."""

import pytest
import torch

from training.train_diffusion import (
    cosine_beta_schedule,
    get_beta_schedule,
    linear_beta_schedule,
)


def test_cosine_schedule_shape_and_bounds():
    betas = cosine_beta_schedule(200)
    assert betas.shape == (200,)
    assert (betas > 0).all() and (betas <= 0.999).all()


def test_cosine_schedule_signal_decays_to_near_zero():
    ab = torch.cumprod(1 - cosine_beta_schedule(200), 0)
    assert (ab[1:] < ab[:-1]).all()
    assert ab[-1] < 0.01  # the linear schedule still keeps about 36% at T=200


def test_get_beta_schedule_dispatch_and_default_unchanged():
    assert torch.equal(get_beta_schedule("linear", 200), linear_beta_schedule(200))
    assert torch.equal(get_beta_schedule("cosine", 200), cosine_beta_schedule(200))
    with pytest.raises(ValueError):
        get_beta_schedule("bogus", 200)
