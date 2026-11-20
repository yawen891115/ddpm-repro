"""Exponential moving average (EMA) of model weights.

After every optimizer step:  shadow = decay * shadow + (1 - decay) * current   (decay 0.9999)

The paper samples from the EMA weights; they are much smoother than the raw weights and
give clearly better FID. With decay 0.9999 the average spans roughly the last 10,000 steps.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()      # the "shadow" copy
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for shadow, current in zip(self.model.parameters(), model.parameters()):
            shadow.lerp_(current, 1.0 - self.decay)   # shadow += (1 - decay) * (current - shadow)
        for shadow, current in zip(self.model.buffers(), model.buffers()):
            shadow.copy_(current)

    def state_dict(self) -> dict:
        return self.model.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state)
