"""The noise-prediction network eps_theta(x_t, t) of DDPM (Appendix B of the paper).

A U-Net in the style of PixelCNN++ / Wide ResNet:

    x (3x32x32) -> conv_in -> [down levels: ResBlocks (+ self-attention at 16x16), downsample]
                -> middle: ResBlock, attention, ResBlock
                -> [up levels: ResBlocks fed with skip connections, upsample]
                -> norm, swish, conv_out
    t -> sinusoidal embedding -> Linear -> swish -> Linear  (added inside every ResBlock)

CIFAR-10 setting: ch=128, ch_mult=(1, 2, 2, 2), 2 ResBlocks per level, attention at 16x16,
dropout 0.1 -> 35.7M parameters.

Module names and layer order follow the authors' TensorFlow code and the PyTorch port
github.com/pesser/pytorch_diffusion, so the official CIFAR-10 weights converted by that
project load into this class unchanged (see scripts/check_official_weights.py).
Initialisation also follows the official code: Glorot-uniform ("fan_avg") weights, zero
biases, and (almost) zero weights for the last layer of every residual branch.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of integer timesteps, as in the Transformer: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32,
                                                      device=t.device) / (half - 1))
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6)


def init_(layer: nn.Module, scale: float = 1.0) -> nn.Module:
    """TensorFlow variance_scaling(scale, 'fan_avg', 'uniform') with zero bias. The official
    code uses scale 1e-10 instead of 0 for "zero-initialised" layers."""
    nn.init.xavier_uniform_(layer.weight, gain=math.sqrt(scale if scale > 0 else 1e-10))
    nn.init.zeros_(layer.bias)
    return layer


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = init_(nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = init_(nn.Conv2d(channels, channels, 3, stride=2, padding=0))

    def forward(self, x):
        # TensorFlow's 'SAME' padding for a stride-2 3x3 conv pads 0 on the top/left
        # and 1 on the bottom/right; PyTorch cannot express that, so we pad by hand.
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, temb_channels: int, dropout: float):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.norm1 = group_norm(in_channels)
        self.conv1 = init_(nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.temb_proj = init_(nn.Linear(temb_channels, out_channels))
        self.norm2 = group_norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = init_(nn.Conv2d(out_channels, out_channels, 3, padding=1), scale=0.0)
        if in_channels != out_channels:
            # 1x1 convolution ("network in network") so the shortcut has the right channels
            self.nin_shortcut = init_(nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x, temb):
        h = self.conv1(swish(self.norm1(x)))
        h = h + self.temb_proj(swish(temb))[:, :, None, None]   # condition on the timestep
        h = self.conv2(self.dropout(swish(self.norm2(h))))
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    """Single-head self-attention over all H*W positions (used at 16x16)."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = group_norm(channels)
        self.q = init_(nn.Conv2d(channels, channels, 1))
        self.k = init_(nn.Conv2d(channels, channels, 1))
        self.v = init_(nn.Conv2d(channels, channels, 1))
        self.proj_out = init_(nn.Conv2d(channels, channels, 1), scale=0.0)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x)
        q = self.q(y).reshape(b, c, h * w).transpose(1, 2)      # (B, HW, C)
        k = self.k(y).reshape(b, c, h * w)                      # (B, C, HW)
        v = self.v(y).reshape(b, c, h * w).transpose(1, 2)      # (B, HW, C)
        attn = torch.softmax(torch.bmm(q, k) * c ** -0.5, dim=-1)   # (B, HW, HW)
        out = torch.bmm(attn, v).transpose(1, 2).reshape(b, c, h, w)
        return x + self.proj_out(out)


class UNet(nn.Module):
    def __init__(self, ch: int = 128, out_ch: int = 3, ch_mult=(1, 2, 2, 2),
                 num_res_blocks: int = 2, attn_resolutions=(16,), dropout: float = 0.1,
                 in_channels: int = 3, resolution: int = 32):
        super().__init__()
        self.ch, self.temb_ch = ch, ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution

        # Timestep embedding MLP
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([init_(nn.Linear(ch, self.temb_ch)),
                                         init_(nn.Linear(self.temb_ch, self.temb_ch))])

        # Downsampling path
        self.conv_in = init_(nn.Conv2d(in_channels, ch, 3, padding=1))
        in_ch_mult = (1,) + tuple(ch_mult)
        curr_res = resolution
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            level = nn.Module()
            level.block, level.attn = nn.ModuleList(), nn.ModuleList()
            block_in, block_out = ch * in_ch_mult[i_level], ch * ch_mult[i_level]
            for _ in range(num_res_blocks):
                level.block.append(ResnetBlock(block_in, block_out, self.temb_ch, dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    level.attn.append(AttnBlock(block_in))
            if i_level != self.num_resolutions - 1:
                level.downsample = Downsample(block_in)
                curr_res //= 2
            self.down.append(level)

        # Middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(block_in, block_in, self.temb_ch, dropout)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(block_in, block_in, self.temb_ch, dropout)

        # Upsampling path (each block also receives a skip connection from the down path)
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            level = nn.Module()
            level.block, level.attn = nn.ModuleList(), nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for i_block in range(num_res_blocks + 1):
                skip_in = ch * (in_ch_mult[i_level] if i_block == num_res_blocks
                                else ch_mult[i_level])
                level.block.append(ResnetBlock(block_in + skip_in, block_out, self.temb_ch,
                                               dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    level.attn.append(AttnBlock(block_in))
            if i_level != 0:
                level.upsample = Upsample(block_in)
                curr_res *= 2
            self.up.insert(0, level)            # keep self.up[i] = resolution level i

        self.norm_out = group_norm(block_in)
        self.conv_out = init_(nn.Conv2d(block_in, out_ch, 3, padding=1), scale=0.0)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = timestep_embedding(t, self.ch)
        temb = self.temb.dense[1](swish(self.temb.dense[0](temb)))

        hs = [self.conv_in(x)]                  # remember every activation for the skips
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        h = hs[-1]
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h, temb)), temb)

        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](torch.cat([h, hs.pop()], dim=1), temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        return self.conv_out(swish(self.norm_out(h)))
