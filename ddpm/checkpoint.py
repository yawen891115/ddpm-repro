"""Resumable checkpoints: model + EMA + optimizer + step + random-number-generator states.

If a long run on a rented GPU is interrupted, `train.py` finds the newest checkpoint in
logs/<expname>/checkpoints and continues from the next step.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def _rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
             "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(ckpt_dir: Path, step: int, model, ema, optimizer, keep: int = 3) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"step_{step:07d}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": _rng_state()}, tmp)
    tmp.replace(path)                                  # atomic rename
    for old in sorted(ckpt_dir.glob("step_*.pt"))[:-keep]:
        old.unlink()
    return path


def latest_checkpoint(ckpt_dir: Path) -> Path | None:
    ckpts = sorted(Path(ckpt_dir).glob("step_*.pt"))
    return ckpts[-1] if ckpts else None


def load_checkpoint(path: Path, model=None, ema=None, optimizer=None,
                    restore_rng: bool = True) -> int:
    """Load what is given (model, EMA, optimizer, RNG state). Returns the saved step.

    Everything is read onto the CPU first: the random-number states must stay CPU byte
    tensors, and load_state_dict copies the weights to whatever device the model is on.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if model is not None:
        model.load_state_dict(ckpt["model"])
    if ema is not None:
        ema.load_state_dict(ckpt["ema"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if restore_rng:
        _set_rng_state(ckpt["rng"])
    return int(ckpt["step"])
