import pytest
import torch

from adseq.diffusion import CosineSchedule, OUSchedule
from adseq.samplers import sample_element, time_grid

M, V = 0.7, 2.5  # data distribution N(M, V)


def gaussian_denoiser(schedule):
    """Exact posterior mean E[x0 | x_u] for x0 ~ N(M, V)."""

    def denoise(x, u, a, s):
        torch.testing.assert_close(torch.stack(schedule.alpha_sigma(u[0])), torch.stack((a, s)))
        x0 = M + a * V / (a**2 * V + s**2) * (x - a * M)
        return x0, (x - a * x0) / s

    return denoise


# The OU schedule is uniform in diffusion time t, which spends few grid points at low noise; it
# needs a finer grid for the same accuracy.
@pytest.mark.parametrize("schedule,steps", [(CosineSchedule(), 200), (OUSchedule(), 1000)], ids=["cosine", "ou"])
@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_recovers_gaussian(schedule, steps, eta):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200_000, 1, generator=g)
    out = sample_element(gaussian_denoiser(schedule), schedule, x, steps=steps, eta=eta, generator=g)
    assert out.mean().item() == pytest.approx(M, abs=0.02)
    assert out.var().item() == pytest.approx(V, rel=0.03)


def test_step_count_and_final_clean_prediction():
    s = CosineSchedule()
    calls = []

    def denoise(x, u, a, s):
        calls.append(u[0].item())
        return torch.full_like(x, 3.0), torch.zeros_like(x)

    out = sample_element(denoise, s, torch.randn(4, 1), steps=7)
    assert len(calls) == 7
    assert calls[0] == pytest.approx(1.0)
    assert calls[-1] == pytest.approx(1 / 7)
    torch.testing.assert_close(out, torch.full((4, 1), 3.0))


def test_single_step_returns_x0_hat():
    s = CosineSchedule()
    out = sample_element(gaussian_denoiser(s), s, torch.randn(1000, 1), steps=1)
    assert out.std().item() < 1e-2  # posterior mean at u = 1 is essentially M
    assert out.mean().item() == pytest.approx(M, abs=1e-2)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        time_grid(0)
    with pytest.raises(ValueError):
        sample_element(lambda x, u, a, s: (x, x), CosineSchedule(), torch.zeros(1, 1), steps=2, eta=2.0)


@pytest.mark.parametrize("V", [1.0, 0.4, 0.1])
def test_second_order_keeps_variance_with_few_steps(V):
    """DDIM (eta = 0) contracts the variance at every step; DPM-Solver++(2M) on the same grid does not."""
    s = CosineSchedule()

    def denoise(x, u, a, sig):
        x0 = a * V / (a**2 * V + sig**2) * x
        return x0, (x - a * x0) / sig

    x = torch.randn(200_000, 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    ddim = sample_element(denoise, s, x, steps=20, solver="ddim").var().item() / V
    dpm = sample_element(denoise, s, x, steps=20, solver="dpmpp2m").var().item() / V
    assert ddim < 0.9
    assert dpm == pytest.approx(1.0, abs=0.04)


def test_solver_validation():
    with pytest.raises(ValueError):
        sample_element(lambda x, u, a, s: (x, x), CosineSchedule(), torch.zeros(1, 1), steps=2, solver="euler")
    with pytest.raises(ValueError):
        sample_element(lambda x, u, a, s: (x, x), CosineSchedule(), torch.zeros(1, 1), steps=2, eta=1.0,
                       solver="dpmpp2m")
