import pytest
import torch

from adseq.config import ModelConfig
from adseq.diffusion import CosineSchedule, to_x0_eps
from adseq.generate import generate, generate_iter
from adseq.model import CausalDenoiser


def make(d_in=1, window=None):
    torch.manual_seed(0)
    return CausalDenoiser(ModelConfig(d_in=d_in, dim=32, depth=2, heads=2, ff_mult=2, window=window,
                                      attention="sdpa")).eval()


def run(m, **kw):
    g = torch.Generator().manual_seed(7)
    return generate(m, CosineSchedule(), "v", steps=4, generator=g, device="cpu", **kw)


def test_prefix_preserved_and_shape():
    m = make()
    prefix = torch.randn(5, 3, 1)
    out = run(m, horizon=4, prefix=prefix)
    assert out.shape == (5, 7, 1)
    assert torch.equal(out[:, :3], prefix)
    assert torch.isfinite(out).all()


def test_prefix_2d_accepted():
    m = make()
    prefix = torch.randn(2, 3)
    assert run(m, horizon=1, prefix=prefix).shape == (2, 4, 1)


def test_unconditional_and_multivariate():
    m = make(d_in=2)
    out = run(m, horizon=6, batch_size=4)
    assert out.shape == (4, 6, 2)


def test_incremental_cache_equals_rebuilt_cache():
    m = make()
    prefix = torch.randn(3, 2, 1)
    inc = run(m, horizon=5, prefix=prefix)
    m.cfg.window = 50  # longer than the sequence: rebuild the cache from the full history at every position
    reb = run(m, horizon=5, prefix=prefix)
    torch.testing.assert_close(inc, reb, rtol=1e-4, atol=1e-5)


def test_window_generation_runs_and_is_reproducible():
    m = make(window=2)
    a = run(m, horizon=6, batch_size=3)
    b = run(m, horizon=6, batch_size=3)
    assert torch.equal(a, b)


def test_long_horizon():
    m = make()
    assert run(m, horizon=40, batch_size=2).shape == (2, 40, 1)


def test_argument_errors():
    m = make()
    with pytest.raises(ValueError):
        run(m, horizon=2)  # neither prefix nor batch_size
    with pytest.raises(ValueError):
        run(m, horizon=2, prefix=torch.randn(2, 3, 2))  # wrong element dimension


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compiled_denoiser_matches_eager():
    m = make().cuda()
    g1 = torch.Generator(device="cuda").manual_seed(3)
    g2 = torch.Generator(device="cuda").manual_seed(3)
    kw = dict(horizon=6, batch_size=8, steps=4, device="cuda")
    eager = generate(m, CosineSchedule(), "v", generator=g1, **kw)
    comp = generate(m, CosineSchedule(), "v", generator=g2, compile=True, **kw)
    torch.testing.assert_close(comp, eager, rtol=1e-3, atol=1e-4)
    again = generate(m, CosineSchedule(), "v", generator=torch.Generator(device="cuda").manual_seed(3),
                     compile=True, **kw)  # reuses the stored buffers and graphs
    torch.testing.assert_close(again, eager, rtol=1e-3, atol=1e-4)
    assert len(m._generation_state) == 1
    m.clear_generation_cache()


@pytest.mark.parametrize("window", [None, 2])
def test_generated_values_match_training_pass(window):
    """With one denoising step, element h is the x0 prediction of the training pass at u = 1 given
    the generated history, so generation and training agree on what the network conditions on."""
    m = make(window=window)
    B, H = 3, 6
    out = generate(m, CosineSchedule(), "v", horizon=H, batch_size=B, steps=1,
                   generator=torch.Generator().manual_seed(11), device="cpu")
    g = torch.Generator().manual_seed(11)
    x_init = torch.stack([torch.randn(B, 1, generator=g) for _ in range(H)], dim=1)
    with torch.no_grad():
        pred = m.forward_train(out, x_init[:, None], torch.ones(B, 1, H))[:, 0]
    a, s = CosineSchedule().alpha_sigma(torch.tensor(1.0))
    x0, _ = to_x0_eps("v", pred, x_init, a, s)
    torch.testing.assert_close(x0, out, rtol=1e-4, atol=1e-5)


def test_autocast_does_not_leak_to_caller():
    m = make()
    it = generate_iter(m, CosineSchedule(), "v", horizon=3, batch_size=2, steps=2, device="cpu",
                       autocast_dtype=torch.bfloat16)
    next(it)
    assert not torch.is_autocast_enabled("cpu")
    assert torch.nn.Linear(2, 2)(torch.randn(1, 2)).dtype == torch.float32
    rest = list(it)
    assert len(rest) == 2
