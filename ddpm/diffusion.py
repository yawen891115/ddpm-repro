"""The forward (noising) and reverse (denoising) processes of DDPM (Ho et al., 2020).

Notation of the paper; the code indexes time as t = 0..T-1 like the authors' code
(code t = 0 is paper step t = 1, "noised once").

    beta_t            variance added at step t (linear from 1e-4 to 0.02)
    alpha_t           = 1 - beta_t
    alpha_bar_t       = prod_{s<=t} alpha_s

Forward process, closed form (Eq. 4):
    q(x_t | x_0) = N( sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I )
    => x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps,   eps ~ N(0, I)

Training (Algorithm 1, L_simple of Eq. 14):
    predict eps from (x_t, t) and minimise || eps - eps_theta(x_t, t) ||^2

Sampling (Algorithm 2):
    x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_theta) + sigma_t z
    implemented, as in the official code, through the posterior q(x_{t-1} | x_t, x_0) with
    x_0 predicted from eps_theta and clipped to [-1, 1] (Eqs. 6-7).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def linear_beta_schedule(timesteps: int, beta_start: float, beta_end: float) -> np.ndarray:
    return np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)


class GaussianDiffusion:
    """Pre-computes every coefficient table once (in float64, like the official code)."""

    def __init__(self, betas: np.ndarray, var_type: str = "fixedlarge", device="cpu"):
        betas = betas.astype(np.float64)
        self.num_timesteps = len(betas)
        self.var_type = var_type
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

        # Posterior q(x_{t-1} | x_t, x_0) = N(coef1 * x_0 + coef2 * x_t, posterior_variance)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        tables = {
            "betas": betas,
            "alphas_cumprod": alphas_cumprod,
            "sqrt_alphas_cumprod": np.sqrt(alphas_cumprod),
            "sqrt_one_minus_alphas_cumprod": np.sqrt(1.0 - alphas_cumprod),
            "sqrt_recip_alphas_cumprod": np.sqrt(1.0 / alphas_cumprod),
            "sqrt_recipm1_alphas_cumprod": np.sqrt(1.0 / alphas_cumprod - 1.0),
            "posterior_variance": posterior_variance,
            # posterior_variance[0] is 0, so its log is clipped to the value at t = 1
            "posterior_log_variance_clipped": np.log(np.append(posterior_variance[1],
                                                               posterior_variance[1:])),
            "posterior_mean_coef1": betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
            "posterior_mean_coef2": (1.0 - alphas_cumprod_prev) * np.sqrt(alphas)
            / (1.0 - alphas_cumprod),
            # Reverse-process variance sigma_t^2: "fixedlarge" = beta_t (first entry replaced
            # by the posterior variance, as in the official code), "fixedsmall" = beta~_t.
            "fixedlarge_log_variance": np.log(np.append(posterior_variance[1], betas[1:])),
        }
        self.tables = {k: torch.tensor(v, dtype=torch.float32, device=device)
                       for k, v in tables.items()}

    def to(self, device) -> "GaussianDiffusion":
        self.tables = {k: v.to(device) for k, v in self.tables.items()}
        return self

    def _extract(self, name: str, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Pick table[t] for every image in the batch, shaped (B, 1, 1, 1) for broadcasting."""
        return self.tables[name][t].reshape(-1, *([1] * (x.dim() - 1)))

    # ------------------------------------------------------------------ forward process
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Sample x_t ~ q(x_t | x_0) in one shot (Eq. 4)."""
        return (self._extract("sqrt_alphas_cumprod", t, x0) * x0
                + self._extract("sqrt_one_minus_alphas_cumprod", t, x0) * noise)

    def training_loss(self, model, x0: torch.Tensor) -> torch.Tensor:
        """Algorithm 1: random t, random noise, regress the noise (L_simple, Eq. 14)."""
        t = torch.randint(0, self.num_timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        return F.mse_loss(model(x_t, t), noise)

    # ------------------------------------------------------------------ reverse process
    def predict_x0_from_eps(self, x_t, t, eps):
        """Invert Eq. 4: x_0 = (x_t - sqrt(1 - alpha_bar_t) eps) / sqrt(alpha_bar_t)."""
        return (self._extract("sqrt_recip_alphas_cumprod", t, x_t) * x_t
                - self._extract("sqrt_recipm1_alphas_cumprod", t, x_t) * eps)

    def q_posterior_mean(self, x0, x_t, t):
        """Mean of q(x_{t-1} | x_t, x_0) (Eq. 7)."""
        return (self._extract("posterior_mean_coef1", t, x_t) * x0
                + self._extract("posterior_mean_coef2", t, x_t) * x_t)

    def p_mean_logvar(self, model, x_t, t, clip_denoised: bool = True):
        """Mean and log-variance of p_theta(x_{t-1} | x_t) and the predicted x_0."""
        eps = model(x_t, t)
        x0_pred = self.predict_x0_from_eps(x_t, t, eps)
        if clip_denoised:
            x0_pred = x0_pred.clamp(-1.0, 1.0)
        mean = self.q_posterior_mean(x0_pred, x_t, t)
        name = ("fixedlarge_log_variance" if self.var_type == "fixedlarge"
                else "posterior_log_variance_clipped")
        return mean, self._extract(name, t, x_t), x0_pred

    def p_sample(self, model, x_t, t, clip_denoised: bool = True) -> torch.Tensor:
        """One step of Algorithm 2: x_t -> x_{t-1}. No noise is added at the last step."""
        mean, logvar, _ = self.p_mean_logvar(model, x_t, t, clip_denoised)
        noise = torch.randn_like(x_t)
        nonzero = (t != 0).float().reshape(-1, *([1] * (x_t.dim() - 1)))
        return mean + nonzero * torch.exp(0.5 * logvar) * noise

    @torch.no_grad()
    def sample(self, model, shape, device, clip_denoised: bool = True,
               progress: bool = False) -> torch.Tensor:
        """Algorithm 2: start from pure noise x_T and denoise T times. Returns x_0 in [-1, 1]."""
        x = torch.randn(shape, device=device)
        steps = reversed(range(self.num_timesteps))
        for i in tqdm(steps, total=self.num_timesteps, disable=not progress, leave=False):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t, clip_denoised)
        return x.clamp(-1.0, 1.0)
