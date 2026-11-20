import math

import numpy as np
import torch

from ddpm.diffusion import GaussianDiffusion, linear_beta_schedule


def make(T=1000):
    return GaussianDiffusion(linear_beta_schedule(T, 1e-4, 0.02))


def test_schedule_endpoints():
    d = make()
    tab = d.tables
    assert math.isclose(tab["betas"][0].item(), 1e-4, rel_tol=1e-6)
    assert math.isclose(tab["betas"][-1].item(), 0.02, rel_tol=1e-6)
    # After T steps almost no signal is left: sqrt(alpha_bar_T) ~ 0.006 (Sec. 4 of the paper).
    assert tab["sqrt_alphas_cumprod"][-1].item() < 0.01


def test_q_sample_has_the_right_mean_and_variance():
    torch.manual_seed(0)
    d = make()
    x0 = torch.full((20000, 1), 0.8)
    t = torch.full((20000,), 300, dtype=torch.long)
    xt = d.q_sample(x0, t, torch.randn_like(x0))
    ab = d.tables["alphas_cumprod"][300].item()
    assert abs(xt.mean().item() - math.sqrt(ab) * 0.8) < 0.02
    assert abs(xt.var().item() - (1 - ab)) < 0.02


def test_posterior_mean_equals_algorithm_2_without_clipping():
    """Official code: mean of q(x_{t-1}|x_t, x0_hat). Paper Algorithm 2: closed form in eps."""
    torch.manual_seed(0)
    d = make()
    xt = torch.randn(8, 3, 4, 4)
    t = torch.randint(1, 1000, (8,))
    eps = torch.randn_like(xt)
    model = lambda x, tt: eps                              # noqa: E731
    mean, _, _ = d.p_mean_logvar(model, xt, t, clip_denoised=False)
    beta = d.tables["betas"][t].view(-1, 1, 1, 1)
    abar = d.tables["alphas_cumprod"][t].view(-1, 1, 1, 1)
    algo2 = (xt - beta / torch.sqrt(1 - abar) * eps) / torch.sqrt(1 - beta)
    assert torch.allclose(mean, algo2, atol=1e-4)


def test_posterior_variance_formula():
    betas = linear_beta_schedule(1000, 1e-4, 0.02)
    d = GaussianDiffusion(betas)
    abar = np.cumprod(1 - betas)
    t = 500
    expected = (1 - abar[t - 1]) / (1 - abar[t]) * betas[t]          # beta~_t (Eq. 7)
    assert math.isclose(d.tables["posterior_variance"][t].item(), expected, rel_tol=1e-5)


def test_reverse_process_with_an_oracle_recovers_the_data_point():
    """If eps_theta is perfect for a one-image dataset, Algorithm 2 must land on that image."""
    torch.manual_seed(0)
    d = make(T=200)
    x0 = torch.rand(2, 3, 8, 8) * 2 - 1

    def oracle(xt, t):
        a = d.tables["sqrt_alphas_cumprod"][t].view(-1, 1, 1, 1)
        s = d.tables["sqrt_one_minus_alphas_cumprod"][t].view(-1, 1, 1, 1)
        return (xt - a * x0) / s

    out = d.sample(oracle, x0.shape, "cpu")
    assert torch.allclose(out, x0, atol=1e-3)


def test_training_loss_is_zero_for_a_perfect_noise_predictor():
    torch.manual_seed(0)
    d = make()
    x0 = torch.zeros(4, 3, 8, 8)                    # with x0 = 0, x_t = sqrt(1-abar) * eps

    def perfect(xt, t):
        return xt / d.tables["sqrt_one_minus_alphas_cumprod"][t].view(-1, 1, 1, 1)

    assert d.training_loss(perfect, x0).item() < 1e-8
