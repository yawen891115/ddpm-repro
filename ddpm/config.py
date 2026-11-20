"""Experiment settings.

Every run is described by one `DDPMConfig`. Values come from a YAML file in `configs/`
and can be overridden on the command line, for example:

    python train.py --config configs/cifar10_paper.yaml --set total_steps=300000 amp=bf16
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class DDPMConfig:
    # ----- experiment -----
    expname: str = "cifar10"
    logdir: str = "logs"              # checkpoints, TensorBoard files, samples -> logdir/expname
    seed: int = 0

    # ----- data -----
    dataset: str = "cifar10"          # cifar10 | toy (generated shapes, for CPU tests)
    datadir: str = "data"             # CIFAR-10 is downloaded here by torchvision
    image_size: int = 32
    random_flip: bool = True          # paper: random horizontal flips on CIFAR-10
    num_workers: int = 4

    # ----- diffusion process (Sec. 4, Appendix B) -----
    timesteps: int = 1000             # T
    beta_start: float = 1e-4          # beta_1
    beta_end: float = 0.02            # beta_T, linear in between
    var_type: str = "fixedlarge"      # sigma_t^2 = beta_t ("fixedlarge") or beta~_t ("fixedsmall")
    clip_denoised: bool = True        # official code clips the predicted x_0 to [-1, 1]

    # ----- U-Net (35.7M parameters for CIFAR-10) -----
    ch: int = 128
    ch_mult: tuple = (1, 2, 2, 2)     # channels 128, 256, 256, 256 at 32, 16, 8, 4 px
    num_res_blocks: int = 2
    attn_resolutions: tuple = (16,)   # self-attention at 16x16
    dropout: float = 0.1

    # ----- optimization -----
    batch_size: int = 128
    lr: float = 2e-4
    warmup: int = 5000                # linear learning-rate warm-up steps
    grad_clip: float = 1.0            # clip the global gradient norm
    ema_decay: float = 0.9999         # exponential moving average of the weights, used for sampling
    total_steps: int = 800_000
    amp: str = "none"                 # none | bf16 (bfloat16 autocast; faster on Ampere/Ada GPUs)

    # ----- logging and checkpoints -----
    log_every: int = 100
    sample_every: int = 20_000        # save a grid of EMA samples
    num_vis_samples: int = 64
    save_every: int = 10_000          # resumable checkpoint
    keep_ckpts: int = 3

    @property
    def expdir(self) -> Path:
        return Path(self.logdir) / self.expname


def load_config(path: str | None, overrides: list[str] | None = None) -> DDPMConfig:
    """Read a YAML file, apply `key=value` overrides and return a checked DDPMConfig."""
    values: dict = {}
    if path is not None:
        with open(path) as f:
            values.update(yaml.safe_load(f) or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        key, text = item.split("=", 1)
        values[key.strip()] = yaml.safe_load(text)

    known = {f.name for f in dataclasses.fields(DDPMConfig)}
    unknown = set(values) - known
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    for key in ("ch_mult", "attn_resolutions"):
        if key in values:
            values[key] = tuple(values[key])
    cfg = DDPMConfig(**values)
    if cfg.amp not in ("none", "bf16"):
        raise ValueError(f"amp must be 'none' or 'bf16', got {cfg.amp!r}")
    return cfg


def save_config(cfg: DDPMConfig, path: Path) -> None:
    data = dataclasses.asdict(cfg)
    data["ch_mult"], data["attn_resolutions"] = list(cfg.ch_mult), list(cfg.attn_resolutions)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
