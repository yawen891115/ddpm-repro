import numpy as np
import torch

from ddpm.ema import EMA
from ddpm.fid import feature_stats, frechet_distance, to_uint8
from ddpm.unet import UNet, timestep_embedding


def test_cifar10_unet_has_35_7m_parameters():
    model = UNet(ch=128, ch_mult=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16,))
    assert sum(p.numel() for p in model.parameters()) == 35_746_307      # paper: 35.7M


def test_unet_shapes_and_official_parameter_names():
    model = UNet(ch=32, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=(16,), dropout=0.0)
    x, t = torch.randn(2, 3, 32, 32), torch.tensor([0, 999])
    assert model(x, t).shape == (2, 3, 32, 32)
    keys = set(model.state_dict())
    for name in ["temb.dense.0.weight", "conv_in.weight", "down.0.block.0.norm1.weight",
                 "down.0.downsample.conv.weight", "down.1.attn.0.q.weight",
                 "down.1.block.0.nin_shortcut.weight", "mid.attn_1.proj_out.weight",
                 "up.1.upsample.conv.weight", "up.0.block.1.temb_proj.weight", "conv_out.bias"]:
        assert name in keys, name


def test_last_layers_start_near_zero_like_the_official_init():
    model = UNet(ch=32, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=(16,), dropout=0.0)
    out = model(torch.randn(2, 3, 32, 32), torch.tensor([5, 50]))
    assert out.abs().max() < 1e-3          # conv_out is initialised with scale 1e-10


def test_timestep_embedding():
    emb = timestep_embedding(torch.tensor([0, 1, 999]), 128)
    assert emb.shape == (3, 128)
    assert torch.allclose(emb[0, :64], torch.zeros(64))      # sin(0) = 0
    assert torch.allclose(emb[0, 64:], torch.ones(64))       # cos(0) = 1


def test_ema_update_math():
    net = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.zeros_(net.weight)
    ema = EMA(net, decay=0.9)
    with torch.no_grad():
        net.weight.fill_(1.0)
    ema.update(net)
    assert torch.allclose(ema.model.weight, torch.full((1, 2), 0.1))   # 0.9 * 0 + 0.1 * 1
    ema.update(net)
    assert torch.allclose(ema.model.weight, torch.full((1, 2), 0.19))


def test_frechet_distance_closed_form():
    rng = np.random.default_rng(0)
    feats = rng.standard_normal((5000, 8))
    mu, sigma = feature_stats(feats)
    assert abs(frechet_distance(mu, sigma, mu, sigma)) < 1e-6
    # Diagonal covariances: FID = |mu1 - mu2|^2 + sum (s1 + s2 - 2 sqrt(s1 s2))
    s1, s2 = np.diag([1.0, 4.0, 9.0]), np.diag([4.0, 1.0, 1.0])
    m1, m2 = np.zeros(3), np.array([1.0, 2.0, 0.0])
    expected = 5.0 + (1 + 4 - 4) + (4 + 1 - 4) + (9 + 1 - 6)
    assert abs(frechet_distance(m1, s1, m2, s2) - expected) < 1e-6


def test_to_uint8_rounding():
    x = torch.tensor([-1.0, 0.0, 1.0, 2.0]).view(1, 1, 2, 2).repeat(1, 3, 1, 1)
    out = to_uint8(x)
    assert out.shape == (1, 2, 2, 3) and out.dtype == np.uint8
    assert out[0, :, :, 0].tolist() == [[0, 128], [255, 255]]


def test_frechet_distance_agrees_with_an_eigenvalue_formula():
    rng = np.random.default_rng(0)
    m1, s1 = feature_stats(rng.standard_normal((3000, 32)))
    m2, s2 = feature_stats(rng.standard_normal((3000, 32)) * 1.3 + 0.2)
    # Tr((S1 S2)^(1/2)) = sum of square roots of the eigenvalues of S1 S2
    eig = np.linalg.eigvals(s1 @ s2).real.clip(min=0)
    expected = (m1 - m2) @ (m1 - m2) + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(eig).sum()
    assert abs(frechet_distance(m1, s1, m2, s2) - expected) < 1e-6
