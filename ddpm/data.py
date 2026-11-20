"""Training data: CIFAR-10 (the paper) or generated toy shapes (for CPU tests).

Images are returned as float tensors in [-1, 1] with shape (3, 32, 32), the range the
diffusion process assumes (the paper scales pixel values {0..255} linearly to [-1, 1]).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def cifar10_uint8(root: str, train: bool = True) -> np.ndarray:
    """All CIFAR-10 images of a split as uint8 (N, 32, 32, 3). Downloads on first use."""
    from torchvision.datasets import CIFAR10
    return CIFAR10(root=root, train=train, download=True).data


class ToyShapes(Dataset):
    """Coloured discs and squares on a two-tone background, generated from a fixed seed.
    Different enough from noise that a small model visibly learns it in minutes on a CPU."""

    def __init__(self, n: int = 4096, size: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
        imgs = np.empty((n, size, size, 3), np.float32)
        for i in range(n):
            bg1, bg2 = rng.uniform(0.0, 1.0, 3), rng.uniform(0.0, 1.0, 3)
            img = bg1 + (bg2 - bg1) * yy[..., None]                   # vertical gradient
            cx, cy, r = rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7), rng.uniform(0.15, 0.3)
            if rng.random() < 0.5:
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2      # disc
            else:
                mask = (abs(xx - cx) < r) & (abs(yy - cy) < r)       # square
            img[mask] = rng.uniform(0.0, 1.0, 3)
            imgs[i] = img
        self.data = (np.clip(imgs, 0, 1) * 255).round().astype(np.uint8)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


class UInt8Images(Dataset):
    """Wraps a uint8 (N, H, W, 3) array: random flip, then scale to [-1, 1], channels first."""

    def __init__(self, images: np.ndarray, random_flip: bool):
        self.images, self.random_flip = images, random_flip

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = torch.from_numpy(np.ascontiguousarray(self.images[i])).permute(2, 0, 1).float()
        if self.random_flip and torch.rand(()) < 0.5:
            x = x.flip(-1)                                            # horizontal flip
        return x / 127.5 - 1.0


def load_train_images(cfg) -> np.ndarray:
    if cfg.dataset == "cifar10":
        return cifar10_uint8(cfg.datadir, train=True)
    if cfg.dataset == "toy":
        return ToyShapes(size=cfg.image_size, seed=cfg.seed).data
    raise ValueError(f"unknown dataset {cfg.dataset!r}")


def infinite_loader(images: np.ndarray, batch_size: int, random_flip: bool, num_workers: int):
    """Yield training batches forever (a new shuffle every epoch)."""
    if batch_size <= 0 or len(images) < batch_size:
        raise ValueError("batch_size must be positive and no larger than the dataset")
    loader = DataLoader(UInt8Images(images, random_flip), batch_size=batch_size, shuffle=True,
                        drop_last=True, num_workers=num_workers, pin_memory=True,
                        persistent_workers=num_workers > 0)
    while True:
        yield from loader
