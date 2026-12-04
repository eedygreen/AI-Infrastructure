"""Checks for analyze_cgan_z_sensitivity.py."""

import torch

from analyze_cgan_z_sensitivity import analyze_generator, checkpoint_order
from model.cgan import Generator


def test_untrained_generator_responds_to_z():
    torch.manual_seed(0)
    r = analyze_generator(Generator(), n_per_class=20)
    assert r["z_effect"] > 0 and r["spread"] > 0
    assert r["layer1_z_over_label"] > 1  # at init the z columns dominate (about 3x)


def test_generator_that_ignores_z_is_detected():
    torch.manual_seed(0)
    gen = Generator()
    with torch.no_grad():
        gen.model[0].weight[:, :100] = 0  # cut every z input of the first layer
    r = analyze_generator(gen, n_per_class=20)
    assert r["z_effect"] < 1e-6
    assert r["z_x5_change"] < 1e-6
    assert r["z_over_label"] < 1e-5
    assert r["layer1_z_over_label"] < 1e-6
    assert r["label_effect"] > 0  # the label still matters


def test_checkpoint_order_puts_final_last_and_sorts_numerically():
    paths = ["a_epochfinal.pt", "a_epoch50.pt", "a_epoch10.pt", "a_epoch100.pt"]
    assert sorted(paths, key=checkpoint_order) == [
        "a_epoch10.pt", "a_epoch50.pt", "a_epoch100.pt", "a_epochfinal.pt",
    ]


def test_analysis_supports_the_diverse_generator():
    from model.cgan import DiverseGenerator

    torch.manual_seed(0)
    r = analyze_generator(DiverseGenerator(), n_per_class=20)
    assert r["z_effect"] > 0 and r["label_effect"] > 0
    assert r["layer1_z_over_label"] > 0
