"""Small helpers shared by the scripts."""

from __future__ import annotations

import contextlib
import math
import random

import numpy as np
import torch

from .config import DDPMConfig
from .diffusion import GaussianDiffusion, linear_beta_schedule
from .unet import UNet


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def amp_context(amp: str, device: torch.device):
    """Return a function that opens the mixed-precision context for each step:
    bfloat16 autocast when amp == "bf16" on a CUDA GPU that supports it, otherwise fp32."""
    if amp not in ("none", "bf16"):
        raise ValueError(f"amp must be 'none' or 'bf16', got {amp!r}")
    if amp == "bf16" and device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
        print("warning: this GPU does not support bfloat16; running in fp32")
    return contextlib.nullcontext


def rng_devices(device: torch.device) -> list:
    """CUDA device indices whose random state torch.random.fork_rng must save and restore."""
    if device.type != "cuda":
        return []
    return [device.index if device.index is not None else torch.cuda.current_device()]


def build_model(cfg: DDPMConfig) -> UNet:
    return UNet(ch=cfg.ch, out_ch=3, ch_mult=cfg.ch_mult, num_res_blocks=cfg.num_res_blocks,
                attn_resolutions=cfg.attn_resolutions, dropout=cfg.dropout,
                resolution=cfg.image_size)


def build_diffusion(cfg: DDPMConfig, device) -> GaussianDiffusion:
    betas = linear_beta_schedule(cfg.timesteps, cfg.beta_start, cfg.beta_end)
    return GaussianDiffusion(betas, cfg.var_type, device)


def image_grid(images: np.ndarray, ncol: int | None = None, pad: int = 1) -> np.ndarray:
    """uint8 (N, H, W, 3) -> one uint8 grid image with white padding."""
    n, h, w, c = images.shape
    ncol = ncol or int(math.ceil(math.sqrt(n)))
    nrow = int(math.ceil(n / ncol))
    grid = np.full((nrow * (h + pad) + pad, ncol * (w + pad) + pad, c), 255, np.uint8)
    for k in range(n):
        r, col = divmod(k, ncol)
        grid[pad + r * (h + pad): pad + r * (h + pad) + h,
             pad + col * (w + pad): pad + col * (w + pad) + w] = images[k]
    return grid
