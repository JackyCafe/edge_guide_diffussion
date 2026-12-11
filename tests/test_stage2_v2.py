import pytest
import torch
from src.models.diffusion_unet import build_diffusion_unet
from src.models.edge_generator import build_edge_generator
from src.utils.config import load_config
from src.diffusion.schedule import DiffusionSchedule
from src.diffusion.sampler import ddim_sample


@pytest.mark.parametrize('channels', [1, 3])
def test_v2_forward_backward_sampling(channels):
    cfg = load_config('configs/stage2_baseline.yaml')
    cfg['model']['base_channels'] = 8
    model = build_diffusion_unet(cfg, channels)
    g1 = build_edge_generator(cfg, channels).eval().requires_grad_(False)
    image = torch.rand(1, channels, 32, 32) * 2 - 1
    mask = torch.zeros(1, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1
    masked = image * (1 - mask) - mask
    known = torch.zeros_like(mask)
    with torch.no_grad():
        edge = g1(torch.cat([masked, mask, known], 1)).sigmoid() * mask
    condition = torch.cat([masked, mask, edge], 1)
    noise = model(image, torch.tensor([5]), condition)
    assert noise.shape == image.shape
    noise.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    schedule = DiffusionSchedule(10, 0.0001, 0.02)
    output = ddim_sample(model.eval(), schedule, condition, steps=2,
                         known_image=image, mask=mask)
    assert torch.isfinite(output).all()
    assert torch.equal(output * (1 - mask), image * (1 - mask))


def test_overfit_config():
    cfg = load_config('configs/stage2_overfit.yaml')
    assert cfg['dataset']['overfit']['num_samples'] == 8
    assert cfg['model']['diffusion_unet']['depth'] == 4
    assert cfg['model']['edge_generator']['residual_blocks'] == 8
