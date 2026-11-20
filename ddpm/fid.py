"""Frechet Inception Distance (FID), the paper's main sample-quality metric (lower is better).

1. Run real and generated images through Inception-v3 and keep the 2048-d pool features.
2. Fit a Gaussian to each set: means mu_r, mu_g and covariances S_r, S_g.
3. FID = ||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^(1/2))

We use the Inception weights ported from the TensorFlow FID code (the `pytorch-fid`
package), so numbers are comparable with the TensorFlow evaluation of the paper up to
small implementation differences. The paper's 3.17 uses 50,000 samples and statistics
of the 50,000 CIFAR-10 *training* images.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import linalg
from tqdm import tqdm


class InceptionFeatures:
    """uint8 images (N, H, W, 3) -> pool3 features (N, 2048)."""

    def __init__(self, device="cpu", batch_size: int = 250):
        from pytorch_fid.inception import InceptionV3   # downloads weights on first use
        block = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
        self.model = InceptionV3([block], resize_input=True, normalize_input=True).to(device)
        self.model.eval()
        self.device, self.batch_size = device, batch_size

    @torch.no_grad()
    def __call__(self, images: np.ndarray, progress: bool = True) -> np.ndarray:
        assert images.dtype == np.uint8 and images.ndim == 4 and images.shape[-1] == 3
        feats = []
        for i in tqdm(range(0, len(images), self.batch_size), disable=not progress,
                      desc="inception"):
            x = torch.from_numpy(images[i:i + self.batch_size]).to(self.device)
            x = x.permute(0, 3, 1, 2).float() / 255.0     # [0, 1], as pytorch-fid expects
            feats.append(self.model(x)[0].squeeze(-1).squeeze(-1).double().cpu().numpy())
        return np.concatenate(feats, axis=0)


def feature_stats(features: np.ndarray):
    """Mean and covariance of a feature matrix (N, D)."""
    return features.mean(axis=0), np.cov(features, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if not np.isfinite(covmean).all():                 # singular product: add a tiny ridge
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):                       # numerical noise gives tiny imaginary parts
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"imaginary component {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """Model output in [-1, 1], (B, 3, H, W) -> uint8 (B, H, W, 3), the format saved to disk."""
    x = ((x.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()
