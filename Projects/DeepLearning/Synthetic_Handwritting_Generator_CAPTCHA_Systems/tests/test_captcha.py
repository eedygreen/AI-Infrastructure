"""Checks for cli/generate_captcha.py (multi-digit CAPTCHA composition)."""

import pytest
import torch

from cli.generate_captcha import build_captcha, parse_digits
from model.diffusion import ConditionalUNet


def test_parse_digits_accepts_four_digits():
    assert parse_digits("4827") == [4, 8, 2, 7]


@pytest.mark.parametrize("bad", ["", "123", "12345", "12a4", "12 4", "-123", "１２３４"])
def test_parse_digits_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        parse_digits(bad)


def test_build_captcha_shape_and_dtype():
    model = ConditionalUNet(num_classes=10).eval()
    out = build_captcha(model, "cpu", [1, 2, 3, 4], gap=4, timesteps=2)
    assert out.shape == (28, 28 * 4 + 4 * 3)
    assert out.dtype.name == "uint8"


def test_build_captcha_is_deterministic_for_a_seed():
    model = ConditionalUNet(num_classes=10).eval()
    torch.manual_seed(0)
    a = build_captcha(model, "cpu", [0, 1, 2, 3], timesteps=2)
    torch.manual_seed(0)
    b = build_captcha(model, "cpu", [0, 1, 2, 3], timesteps=2)
    assert (a == b).all()
