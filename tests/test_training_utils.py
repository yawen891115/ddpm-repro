"""Regression tests for training/sampling helpers (run on a CPU, cover GPU-relevant logic)."""

import pytest
import torch

from ddpm.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from ddpm.config import load_config
from ddpm.ema import EMA
from ddpm.utils import amp_context, build_diffusion, build_model, rng_devices
from sample import generate
from train import save_sample_grid

TINY = ["ch=32", "ch_mult=[1,2]", "num_res_blocks=1", "timesteps=3", "num_vis_samples=2",
        "dropout=0.0"]


def tiny():
    cfg = load_config("configs/smoke.yaml", TINY)
    model = build_model(cfg)
    return cfg, model, build_diffusion(cfg, "cpu")


def test_checkpoints_are_read_onto_the_cpu(tmp_path, monkeypatch):
    """If a checkpoint were loaded with map_location='cuda', the saved RNG states would become
    CUDA tensors and torch.set_rng_state would fail when resuming on a GPU."""
    cfg, model, _ = tiny()
    ema, opt = EMA(model), torch.optim.Adam(model.parameters())
    save_checkpoint(tmp_path, 7, model, ema, opt)
    real_load, seen = torch.load, []

    def checked_load(*args, **kwargs):
        seen.append(kwargs.get("map_location"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)
    assert load_checkpoint(latest_checkpoint(tmp_path), model, ema, opt) == 7
    assert seen == ["cpu"]


def test_sample_grid_leaves_the_training_random_state_alone(tmp_path):
    cfg, model, diffusion = tiny()
    torch.manual_seed(0)
    torch.rand(3)
    expected = torch.rand(5)

    torch.manual_seed(0)
    torch.rand(3)
    save_sample_grid(cfg, diffusion, model.eval(), torch.device("cpu"), tmp_path / "grid.png")
    assert torch.equal(torch.rand(5), expected)
    assert (tmp_path / "grid.png").exists()


def test_fork_rng_covers_the_training_gpu():
    assert rng_devices(torch.device("cpu")) == []
    assert rng_devices(torch.device("cuda", 0)) == [0]
    assert rng_devices(torch.device("cuda", 1)) == [1]


def test_amp_setting():
    with amp_context("none", torch.device("cpu"))():
        pass
    with amp_context("bf16", torch.device("cpu"))():          # bf16 only applies on a GPU
        assert not torch.is_autocast_enabled()
    with pytest.raises(ValueError):
        amp_context("fp16", torch.device("cpu"))
    with pytest.raises(ValueError):
        load_config("configs/smoke.yaml", ["amp=fp16"])


def test_resumed_sampling_refuses_different_settings(tmp_path):
    cfg, model, _ = tiny()
    out = tmp_path / "samples"
    images = generate(cfg, model.eval(), out, num_samples=4, batch_size=2, device="cpu")
    assert images.shape == (4, 32, 32, 3)
    again = generate(cfg, model, out, num_samples=4, batch_size=2, device="cpu")   # resumes
    assert (again == images).all()
    with pytest.raises(SystemExit):
        generate(cfg, model, out, num_samples=4, batch_size=3, device="cpu")
