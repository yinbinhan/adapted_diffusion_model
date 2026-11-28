import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from adseq.config import RunConfig
from adseq.trainer import EMA, Trainer, load_model, lr_lambda

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def reset_accelerate():
    from accelerate.state import AcceleratorState, GradientState

    AcceleratorState._reset_state(True)
    GradientState._reset_state()
    yield
    AcceleratorState._reset_state(True)
    GradientState._reset_state()


def tiny_cfg(run_dir, **train):
    cfg = RunConfig()
    cfg = cfg.override([
        "model.dim=32", "model.depth=2", "model.heads=2", "model.ff_mult=2", "model.attention=sdpa",
        "train.precision=fp32", "train.batch_size=4", "train.warmup_steps=2", "train.max_steps=6",
        "train.log_every=1", "train.ckpt_every=3", f"train.run_dir={run_dir}",
    ])
    return cfg.override([f"train.{k}={v}" for k, v in train.items()])


def data(N=32, H=5, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((N, H))).float()


def params(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_lr_schedule_values():
    f = lr_lambda(warmup=10, total=110, min_ratio=0.1)
    assert f(0) == pytest.approx(0.1)
    assert f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.55)
    assert f(110) == pytest.approx(0.1)
    assert f(500) == pytest.approx(0.1)


def test_ema_formula():
    m = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        m.weight.fill_(0.0)
    ema = EMA(m, decay=0.5)
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema.update(m)  # decay min(0.5, 1/10) = 0.1
    assert ema.shadow["weight"].item() == pytest.approx(0.9)
    ema.update(m)  # decay min(0.5, 2/11)
    assert ema.shadow["weight"].item() == pytest.approx(0.9 + 0.1 * (1 - 2 / 11))
    assert ema.num_updates == 2


def test_train_save_load(tmp_path):
    t = Trainer(tiny_cfg(tmp_path / "run"), data(), cli_args={"x": 1})
    t.train()
    run = tmp_path / "run"
    assert (run / "config.yaml").exists() and (run / "meta.json").exists()
    assert json.loads((run / "meta.json").read_text())["cli_args"] == {"x": 1}
    lines = (run / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 6 and all(np.isfinite(json.loads(s)["loss"]) for s in lines)
    assert t.ema.num_updates == 6 and t.step == 6
    assert (run / "checkpoints" / "step-00000003.pt").exists()
    model, schedule, normalizer, cfg = load_model(run / "checkpoints" / "latest.pt")
    assert cfg.train.max_steps == 6 and normalizer.mean is not None
    raw, *_ = load_model(run / "checkpoints" / "latest.pt", use_ema=False)
    torch.testing.assert_close(params(raw), params(t.raw_model).cpu())


def test_resume_is_exact(tmp_path):
    a = Trainer(tiny_cfg(tmp_path / "a"), data())
    a.train()
    b = Trainer(tiny_cfg(tmp_path / "b"), data(), resume=str(tmp_path / "a" / "checkpoints" / "step-00000003.pt"))
    assert b.step == 3
    b.train()
    # Bitwise on CPU; CUDA attention backward kernels are not deterministic.
    tol = dict(rtol=1e-4, atol=1e-6) if torch.cuda.is_available() else dict(rtol=0, atol=0)
    torch.testing.assert_close(params(b.raw_model), params(a.raw_model), **tol)
    for k in a.ema.shadow:
        torch.testing.assert_close(b.ema.shadow[k], a.ema.shadow[k], **tol)


def _reset():
    from accelerate.state import AcceleratorState, GradientState

    AcceleratorState._reset_state(True)
    GradientState._reset_state()


def test_resume_checks_compatibility(tmp_path):
    a = Trainer(tiny_cfg(tmp_path / "a"), data())
    a.train()
    ckpt = str(tmp_path / "a" / "checkpoints" / "latest.pt")
    _reset()
    b = Trainer(tiny_cfg(tmp_path / "a"), data(), resume=ckpt)  # resuming into the same run_dir is allowed
    torch.testing.assert_close(b.normalizer.std, a.normalizer.std)
    bad = [
        (tiny_cfg(tmp_path / "c"), data() * 2),  # same shape, different values
        (tiny_cfg(tmp_path / "c"), data(N=40)),
        (tiny_cfg(tmp_path / "c").override(["model.depth=3"]), data()),
        (tiny_cfg(tmp_path / "c", lr=1e-2), data()),
        (tiny_cfg(tmp_path / "c", seed=5), data()),
    ]
    for cfg, x in bad:
        _reset()
        with pytest.raises(ValueError):
            Trainer(cfg, x, resume=ckpt)


def test_refuses_fresh_run_in_used_run_dir(tmp_path):
    Trainer(tiny_cfg(tmp_path / "a", max_steps=1), data()).train()
    _reset()
    with pytest.raises(ValueError):
        Trainer(tiny_cfg(tmp_path / "a"), data())


def test_checkpoint_loads_with_weights_only(tmp_path):
    Trainer(tiny_cfg(tmp_path / "a", max_steps=3), data()).train()
    state = torch.load(tmp_path / "a" / "checkpoints" / "latest.pt", weights_only=True)
    assert state["step"] == 3 and "content_sha256" in state["data"]


def test_grad_accumulation_matches_large_batch(tmp_path, monkeypatch):
    import adseq.trainer as T

    def deterministic_loss(model, schedule, x0, *args, **kwargs):
        B, H, _ = x0.shape
        return model(x0, x0[:, None], torch.full((B, 1, H), 0.5, device=x0.device)).float().pow(2).mean()

    monkeypatch.setattr(T, "diffusion_loss", deterministic_loss)
    a = Trainer(tiny_cfg(tmp_path / "a", batch_size=8, grad_accum=1, max_steps=2), data())
    a.train()
    _reset()
    b = Trainer(tiny_cfg(tmp_path / "b", batch_size=4, grad_accum=2, max_steps=2), data())
    b.train()
    torch.testing.assert_close(params(b.raw_model), params(a.raw_model), rtol=1e-5, atol=1e-6)


def test_grad_accumulation_counts_optimizer_steps(tmp_path):
    t = Trainer(tiny_cfg(tmp_path / "r", grad_accum=2, max_steps=3), data(N=32))
    t.train()
    assert t.step == 3 and t.ema.num_updates == 3
    assert t.epoch == 0 and t.batch_in_epoch == 6  # 6 micro-batches of the 8 per epoch
    assert t.lr_scheduler.last_epoch == 3


def test_epoch_rollover(tmp_path):
    t = Trainer(tiny_cfg(tmp_path / "r", max_steps=10), data(N=16))  # 4 batches per epoch
    t.train()
    assert t.epoch == 2 and t.batch_in_epoch == 2


def test_rejects_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        Trainer(tiny_cfg(tmp_path / "r", batch_size=64), data(N=32))
    with pytest.raises(ValueError):
        Trainer(tiny_cfg(tmp_path / "r"), torch.randn(32, 5, 3))  # d_in mismatch


_DDP_SCRIPT = r"""
import os, sys, torch
sys.path.insert(0, {root!r})
from adseq.config import RunConfig
from adseq.trainer import Trainer
import numpy as np
cfg = RunConfig().override(["model.dim=32", "model.depth=2", "model.heads=2", "model.attention=sdpa",
    "train.precision=fp32", "train.batch_size=4", "train.max_steps=3", "train.warmup_steps=1",
    "train.log_every=1", "train.ckpt_every=100", "train.run_dir={run}"])
x = torch.from_numpy(np.random.default_rng(0).standard_normal((32, 5))).float()
t = Trainer(cfg, x)
first = t._next_batch()
t.batch_in_epoch -= 1
torch.save(first, os.path.join({out!r}, f"batch{{os.environ['RANK']}}.pt"))
t.train()
p = torch.cat([q.detach().flatten() for q in t.raw_model.parameters()])
torch.save(p, os.path.join({out!r}, f"rank{{os.environ['RANK']}}.pt"))
"""


def test_two_process_ddp_keeps_ranks_in_sync(tmp_path):
    script = tmp_path / "ddp.py"
    script.write_text(_DDP_SCRIPT.format(root=str(ROOT), run=str(tmp_path / "run"), out=str(tmp_path)))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    procs = []
    for rank in range(2):
        env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                   WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2", CUDA_VISIBLE_DEVICES="")
        procs.append(subprocess.Popen([sys.executable, str(script)], env=env))
    assert all(p.wait(timeout=600) == 0 for p in procs)
    p0, p1 = torch.load(tmp_path / "rank0.pt"), torch.load(tmp_path / "rank1.pt")
    torch.testing.assert_close(p0, p1, rtol=0, atol=0)
    b0, b1 = torch.load(tmp_path / "batch0.pt"), torch.load(tmp_path / "batch1.pt")
    assert not (b0[:, None] == b1[None]).all(dim=(-1, -2)).any()  # the ranks draw disjoint samples
