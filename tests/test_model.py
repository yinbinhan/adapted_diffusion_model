import pytest
import torch

from adseq.config import ModelConfig
from adseq.diffusion import CosineSchedule, diffusion_loss
from adseq.model import CausalDenoiser

TOL = dict(rtol=1e-4, atol=1e-5)


def make(d_in=1, window=None, attention="sdpa", seed=0):
    torch.manual_seed(seed)
    cfg = ModelConfig(d_in=d_in, dim=32, depth=2, heads=2, ff_mult=2, window=window, attention=attention)
    return CausalDenoiser(cfg).eval()


def batch(B=3, K=1, H=7, d=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(B, H, d, generator=g)
    xt = torch.randn(B, K, H, d, generator=g)
    u = torch.rand(B, K, H, generator=g)
    return x0, xt, u


@pytest.mark.parametrize("d_in", [1, 2])
def test_non_anticipative(d_in):
    m = make(d_in)
    x0, xt, u = batch(d=d_in)
    with torch.no_grad():
        y = m.forward_train(x0, xt, u)
        for i in range(x0.shape[1]):
            x0b = x0.clone()
            x0b[:, i:] += 10 * torch.randn_like(x0b[:, i:])  # current and future clean values
            xtb = xt.clone()
            others = [j for j in range(x0.shape[1]) if j != i]
            xtb[:, :, others] += 10.0  # noisy inputs of other targets
            yb = m.forward_train(x0b, xtb, u)
            torch.testing.assert_close(yb[:, :, i], y[:, :, i], **TOL)


def test_depends_on_past():
    m = make()
    x0, xt, u = batch()
    with torch.no_grad():
        y = m.forward_train(x0, xt, u)
        x0b = x0.clone()
        x0b[:, 2] += 1.0
        yb = m.forward_train(x0b, xt, u)
    assert (yb[:, :, 3] - y[:, :, 3]).abs().max() > 1e-4


def test_noise_streams_are_independent_queries():
    m = make()
    x0, xt, u = batch(K=1)
    with torch.no_grad():
        y1 = m.forward_train(x0, xt, u)
        y2 = m.forward_train(x0, torch.cat((xt, xt + 1), 1), torch.cat((u, u), 1))
    torch.testing.assert_close(y2[:, :1], y1, **TOL)


@pytest.mark.parametrize("d_in", [1, 2])
def test_cache_matches_training_pass(d_in):
    m = make(d_in)
    x0, xt, u = batch(d=d_in)
    with torch.no_grad():
        y = m.forward_train(x0, xt, u)[:, 0]
        for i in range(x0.shape[1]):
            cache = m.new_cache(x0.shape[0], "cpu")
            if i > 0:
                m.extend(cache, x0[:, :i])
            out = m.denoise(cache, xt[:, 0, i], u[:, 0, i], position=i + 1)
            torch.testing.assert_close(out, y[:, i], **TOL)


def test_incremental_cache_equals_prefix_encoding():
    m = make()
    x0, xt, u = batch(H=6)
    with torch.no_grad():
        a = m.new_cache(3, "cpu", capacity=2)  # forces growth
        for i in range(5):
            m.extend(a, x0[:, i : i + 1])
        b = m.new_cache(3, "cpu")
        m.extend(b, x0[:, :5])
        oa = m.denoise(a, xt[:, 0, 5], u[:, 0, 5], 6)
        ob = m.denoise(b, xt[:, 0, 5], u[:, 0, 5], 6)
    torch.testing.assert_close(oa, ob, **TOL)
    assert a.length == b.length == 6


def test_window_at_least_length_equals_full_history():
    m = make()
    x0, xt, u = batch(K=2)
    with torch.no_grad():
        full = m.forward_train(x0, xt, u)
        win = m._forward_train_window(x0, xt, u, W=x0.shape[1] + 2)
    torch.testing.assert_close(win, full, **TOL)


def test_window_forgets_old_history():
    W = 3
    m = make(window=W)
    x0, xt, u = batch(H=9)
    with torch.no_grad():
        y = m.forward_train(x0, xt, u)
        for i in range(W + 1, 9):
            x0b = x0.clone()
            x0b[:, : i - W] += 10.0
            torch.testing.assert_close(m.forward_train(x0b, xt, u)[:, :, i], y[:, :, i], **TOL)
        x0c = x0.clone()
        x0c[:, 5] += 1.0
        assert (m.forward_train(x0c, xt, u)[:, :, 6] - y[:, :, 6]).abs().max() > 1e-4


def test_window_cache_matches_training_pass():
    W = 3
    m = make(window=W)
    x0, xt, u = batch(H=8)
    with torch.no_grad():
        y = m.forward_train(x0, xt, u)[:, 0]
        for i in range(8):
            s = max(0, i - W)
            cache = m.new_cache(3, "cpu")
            if i > s:
                m.extend(cache, x0[:, s:i], start_position=s + 1)
            torch.testing.assert_close(m.denoise(cache, xt[:, 0, i], u[:, 0, i], i + 1), y[:, i], **TOL)


def test_runs_beyond_any_fixed_length():
    m = make()
    for H in (1, 5, 64):
        x0, xt, u = batch(H=H)
        with torch.no_grad():
            assert torch.isfinite(m.forward_train(x0, xt, u)).all()


def test_loss_backward():
    m = make().train()
    x0, _, _ = batch(H=10)
    loss = diffusion_loss(m, CosineSchedule(), x0, "v", noise_samples=2)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in m.parameters())


def test_invalid_config():
    with pytest.raises(ValueError):
        CausalDenoiser(ModelConfig(dim=30, heads=4))
    with pytest.raises(ValueError):
        CausalDenoiser(ModelConfig(window=0))
    with pytest.raises(ValueError):
        CausalDenoiser(ModelConfig(attention="magic"))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flex_matches_sdpa_on_gpu():
    torch.manual_seed(0)
    cfg = dict(d_in=1, dim=64, depth=2, heads=4, ff_mult=2)
    flex = CausalDenoiser(ModelConfig(**cfg, attention="flex")).cuda().eval()
    sdpa = CausalDenoiser(ModelConfig(**cfg, attention="sdpa")).cuda().eval()
    sdpa.load_state_dict(flex.state_dict())
    x0, xt, u = (t.cuda() for t in batch(B=4, K=2, H=50))
    with torch.no_grad():
        torch.testing.assert_close(flex.forward_train(x0, xt, u), sdpa.forward_train(x0, xt, u),
                                   rtol=1e-3, atol=1e-4)


def test_decode_attention_matches_sdpa():
    from adseq.model import decode_attention

    torch.manual_seed(0)
    B, h, C, hd, L = 3, 2, 9, 8, 5
    q, ks, vs = (torch.randn(B, h, 1, hd) for _ in range(3))
    kc, vc = torch.randn(B, h, C, hd), torch.randn(B, h, C, hd)
    valid = torch.arange(C) < L
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, torch.cat((kc[:, :, :L], ks), 2), torch.cat((vc[:, :, :L], vs), 2))
    torch.testing.assert_close(decode_attention(q, kc, vc, ks, vs, valid), ref, rtol=1e-5, atol=1e-6)
