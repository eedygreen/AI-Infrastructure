"""Shape/behaviour checks for the Phase 2 architectures (tasks/003)."""

import torch

from model.cgan import Discriminator, Generator
from model.diffusion import ConditionalUNet, ResidualBlock, timestep_embedding

B, NUM_CLASSES, Z_DIM = 4, 10, 100


def _labels():
    return torch.randint(0, NUM_CLASSES, (B,))


def test_generator_output_shape_and_tanh_range():
    g = Generator(z_dim=Z_DIM, num_classes=NUM_CLASSES).eval()
    img = g(torch.randn(B, Z_DIM), _labels())
    assert img.shape == (B, 1, 28, 28)
    assert img.min() >= -1 and img.max() <= 1


def test_generator_is_conditioned_on_label():
    g = Generator().eval()
    z = torch.randn(1, Z_DIM)
    a = g(z, torch.tensor([0]))
    b = g(z, torch.tensor([1]))
    assert not torch.allclose(a, b)


def test_discriminator_output_shape_and_conditioning():
    d = Discriminator(num_classes=NUM_CLASSES).eval()
    img = torch.randn(1, 1, 28, 28)
    out0 = d(img, torch.tensor([0]))
    out1 = d(img, torch.tensor([1]))
    assert out0.shape == (1, 1)
    assert 0 <= out0.item() <= 1
    assert not torch.allclose(out0, out1)


def test_timestep_embedding_shape():
    t = torch.arange(B)
    assert timestep_embedding(t, 128).shape == (B, 128)
    assert timestep_embedding(t, 127).shape == (B, 127)


def test_residual_block_shape_and_conditioning():
    blk = ResidualBlock(8, 16, time_dim=128, num_classes=NUM_CLASSES).eval()
    x, t = torch.randn(B, 8, 14, 14), torch.randn(B, 128)
    out = blk(x, t, _labels())
    assert out.shape == (B, 16, 14, 14)
    assert not torch.allclose(blk(x, t, torch.zeros(B, dtype=torch.long)),
                              blk(x, t, torch.ones(B, dtype=torch.long)))


def test_unet_predicts_noise_of_input_shape():
    unet = ConditionalUNet(num_classes=NUM_CLASSES).eval()
    x = torch.randn(B, 1, 28, 28)
    out = unet(x, torch.randint(0, 200, (B,)), _labels())
    assert out.shape == x.shape


def test_unet_depends_on_timestep_and_label():
    unet = ConditionalUNet().eval()
    x = torch.randn(1, 1, 28, 28)
    base = unet(x, torch.tensor([10]), torch.tensor([0]))
    assert not torch.allclose(base, unet(x, torch.tensor([150]), torch.tensor([0])))
    assert not torch.allclose(base, unet(x, torch.tensor([10]), torch.tensor([5])))


def test_unet_backward_reaches_all_parameters():
    unet = ConditionalUNet()
    out = unet(torch.randn(B, 1, 28, 28), torch.randint(0, 200, (B,)), _labels())
    out.pow(2).mean().backward()
    assert all(p.grad is not None for p in unet.parameters())


def test_unet_respects_custom_time_dim():
    unet = ConditionalUNet(time_dim=64).eval()
    x = torch.randn(B, 1, 28, 28)
    assert unet(x, torch.randint(0, 200, (B,)), _labels()).shape == x.shape
