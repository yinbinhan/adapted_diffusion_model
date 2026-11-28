"""End-to-end check against a known optimum (slow; GPU recommended).

For a Gaussian process every conditional law x^h | x^{[1:h)} is Gaussian, so the Bayes-optimal
denoiser E[x^h | x_u^h, x^{[1:h)}] and its mean squared error are available in closed form. A model
trained by the full pipeline (normalization, masking, time sampling, loss, optimizer, EMA) must get
close to that optimum at every noise level and far below the error of a history-blind denoiser.
"""

import os

import numpy as np
import pytest
import torch

from adseq.config import RunConfig
from adseq.diffusion import to_x0_eps
from adseq.trainer import Trainer

H = 16


def covariance(H: int) -> np.ndarray:
    i = np.arange(H)
    return np.exp(-np.abs(i[:, None] - i[None, :]) ** 0.8 / 4.0)


def conditionals(S: np.ndarray):
    """Regression weights and residual variances of x^h on x^{[1:h)}."""
    weights, var = [], []
    for h in range(S.shape[0]):
        if h == 0:
            weights.append(np.zeros(0))
            var.append(S[0, 0])
            continue
        w = np.linalg.solve(S[:h, :h], S[:h, h])
        weights.append(w)
        var.append(S[h, h] - S[:h, h] @ w)
    return weights, np.array(var)


@pytest.mark.slow
def test_gp_denoiser_approaches_bayes_optimum(tmp_path):
    from accelerate.state import AcceleratorState, GradientState

    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    rng = np.random.default_rng(0)
    S = covariance(H)
    L = np.linalg.cholesky(S)
    # Many sequences relative to the step budget, so the check measures fitting, not memorization.
    train = torch.from_numpy(rng.standard_normal((262144, H)) @ L.T).float()
    test = torch.from_numpy(rng.standard_normal((4096, H)) @ L.T).float()

    cuda = torch.cuda.is_available()
    steps = int(os.environ.get("ADSEQ_GP_STEPS", 3000 if cuda else 400))
    cfg = RunConfig().override([
        "model.dim=128", "model.depth=4", "model.heads=4", "model.ff_mult=4",
        "train.normalization=global", "train.batch_size=512", "train.noise_samples=4",
        "train.lr=1e-3", "train.warmup_steps=200", f"train.max_steps={steps}",
        "train.ema_decay=0.995", f"train.precision={'bf16' if cuda else 'fp32'}",
        "train.log_every=500", "train.ckpt_every=100000", f"train.run_dir={tmp_path / 'run'}",
    ])
    trainer = Trainer(cfg, train)
    trainer.train()
    model = trainer.raw_model
    trainer.ema.copy_to(model)
    model.eval()
    dev = next(model.parameters()).device

    weights, var = conditionals(S)
    report = {}
    report_train = {}
    for u_val in (0.3, 0.5, 0.7):
        report[u_val] = evaluate(model, trainer.schedule, test, var, u_val, dev)
        report_train[u_val] = evaluate(model, trainer.schedule, train[:4096], var, u_val, dev)
    rounded = {u: tuple(round(v, 4) for v in r) + (round(r[0] / r[1], 3),) for u, r in report.items()}
    print("GP_REPORT test", rounded)
    print("GP_REPORT train", {u: round(r[0] / r[1], 3) for u, r in report_train.items()})
    for model_mse, optimal, blind in report.values():
        assert optimal < 0.8 * blind  # the history matters at these noise levels
        assert model_mse < (1.10 if cuda else 1.5) * optimal


def evaluate(model, schedule, data, var, u_val, dev):
    """Model x0-MSE, Bayes-optimal MSE and history-blind MSE at diffusion time ``u_val``."""
    g = torch.Generator().manual_seed(1)
    n = data.shape[0]
    u = torch.full((n, 1, H), u_val)
    a, s = schedule.alpha_sigma(u)
    eps = torch.randn(n, 1, H, 1, generator=g)
    x0 = data[:, None, :, None]
    xt = a[..., None] * x0 + s[..., None] * eps
    with torch.no_grad():
        pred = model.forward_train(data[..., None].to(dev), xt.to(dev), u.to(dev)).cpu().float()
    x0_hat, _ = to_x0_eps("v", pred, xt, a[..., None], s[..., None])
    model_mse = ((x0_hat - x0) ** 2).mean().item()
    a2, s2 = a[0, 0, 0].item() ** 2, s[0, 0, 0].item() ** 2
    optimal = float(np.mean(var * s2 / (a2 * var + s2)))
    blind = s2 / (a2 + s2)  # denoiser that ignores the history (marginal variance 1)
    return model_mse, optimal, blind
