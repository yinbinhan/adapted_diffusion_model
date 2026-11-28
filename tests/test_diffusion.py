import math

import pytest
import torch

from adseq.config import RunConfig
from adseq.diffusion import (
    CosineSchedule,
    OUSchedule,
    eps_equivalent_weight,
    target,
    to_x0_eps,
)

KINDS = ["v", "eps", "x0"]


def test_cosine_endpoints_and_monotone():
    s = CosineSchedule(-15.0, 15.0)
    u = torch.linspace(0, 1, 101)
    lam = s.logsnr(u)
    assert torch.all(lam[1:] < lam[:-1])
    assert lam[0].item() == pytest.approx(15.0, abs=1e-4)
    assert lam[-1].item() == pytest.approx(-15.0, abs=1e-4)
    a, sig = s.alpha_sigma(u)
    torch.testing.assert_close(a**2 + sig**2, torch.ones_like(a))


def test_ou_matches_manuscript_formulas():
    s = OUSchedule(t0=1e-3, T=10.0)
    u = torch.rand(50)
    t = 1e-3 + u * (10.0 - 1e-3)
    a, sig = s.alpha_sigma(u)
    torch.testing.assert_close(a, torch.exp(-t / 2), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sig**2, 1 - torch.exp(-t), rtol=1e-5, atol=1e-6)


def test_schedule_validation():
    with pytest.raises(ValueError):
        CosineSchedule(1.0, 0.0)
    with pytest.raises(ValueError):
        OUSchedule(t0=0.0, T=1.0)


@pytest.mark.parametrize("kind", KINDS)
def test_parameterization_round_trip(kind):
    torch.manual_seed(0)
    s = CosineSchedule()
    u = torch.rand(1000).clamp(0.01, 0.99)
    a, sig = s.alpha_sigma(u)
    x0, eps = torch.randn(1000), torch.randn(1000)
    xt = a * x0 + sig * eps
    x0_hat, eps_hat = to_x0_eps(kind, target(kind, x0, eps, a, sig), xt, a, sig)
    torch.testing.assert_close(x0_hat, x0, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(eps_hat, eps, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_eps_equivalent_weight(kind):
    torch.manual_seed(1)
    s = CosineSchedule()
    u = torch.rand(500).clamp(0.05, 0.95)
    a, sig = s.alpha_sigma(u)
    x0, eps = torch.randn(500), torch.randn(500)
    xt = a * x0 + sig * eps
    tgt = target(kind, x0, eps, a, sig)
    pred = tgt + 0.1 * torch.randn(500)
    _, eps_hat = to_x0_eps(kind, pred, xt, a, sig)
    lhs = eps_equivalent_weight(kind, a, sig) * (pred - tgt) ** 2
    torch.testing.assert_close(lhs, (eps_hat - eps) ** 2, rtol=1e-3, atol=1e-5)


def test_unknown_kind_raises():
    z = torch.zeros(1)
    with pytest.raises(ValueError):
        target("score", z, z, z, z)
    with pytest.raises(ValueError):
        to_x0_eps("score", z, z, z, z)


def test_config_yaml_round_trip(tmp_path):
    cfg = RunConfig().override(["model.window=8", "train.lr=1e-3", "diffusion.parameterization=eps"])
    p = tmp_path / "c.yaml"
    cfg.save(p)
    back = RunConfig.load(p)
    assert back == cfg
    assert back.model.window == 8 and math.isclose(back.train.lr, 1e-3)
    with pytest.raises(ValueError):
        cfg.override(["model.nope=1"])
    with pytest.raises(ValueError):
        RunConfig.from_dict({"model": {"bogus": 1}})
    with pytest.raises(ValueError):
        cfg.override(["model.depth=2.5"])
    assert cfg.override(["train.num_samples=null"]).train.num_samples is None
    assert cfg.override(["train.betas=[0.9, 0.95]"]).train.betas == (0.9, 0.95)
