"""Throughput, memory and sampling-latency benchmark (CUDA).

    python benchmarks/benchmark.py [--old_repo PATH] [--out results.json]

Compares this package with the previous implementation (``diffusion_factor_model``) when
``--old_repo`` points at a checkout of it. Both models use dim 256, depth 8, 4 heads, ff_mult 2 and
bf16 autocast. Training throughput counts loss terms (target positions x noise draws) per second.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adseq.config import ModelConfig  # noqa: E402
from adseq.diffusion import CosineSchedule, diffusion_loss  # noqa: E402
from adseq.generate import generate  # noqa: E402
from adseq.model import CausalDenoiser  # noqa: E402

DEV = "cuda"
BF16 = torch.bfloat16


def timed(fn, reps: int = 10, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def peak_mem(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**30


def new_model(attention: str = "auto") -> CausalDenoiser:
    return CausalDenoiser(ModelConfig(dim=256, depth=8, heads=4, ff_mult=2, attention=attention)).to(DEV)


def bench_new_train(H: int, B: int, K: int) -> dict:
    m = new_model().train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    sched = CosineSchedule()
    x0 = torch.randn(B, H, 1, device=DEV)

    def step():
        with torch.autocast("cuda", dtype=BF16):
            loss = diffusion_loss(m, sched, x0, "v", noise_samples=K)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    t = timed(step)
    return {"s_per_step": t, "loss_terms_per_s": B * H * K / t, "peak_gib": peak_mem(step)}


def bench_new_sample(H: int, n: int, steps: int, compile: bool = False, dtype=BF16) -> dict:
    m = new_model().eval()

    def run():
        generate(m, CosineSchedule(), "v", horizon=H, batch_size=n, steps=steps, device=DEV, autocast_dtype=dtype,
                 compile=compile)

    t = timed(run, reps=1, warmup=1)
    return {"s_total": t, "steps": steps, "batch": n, "compile": compile, "dtype": str(dtype)}


def old_modules(old_repo: str):
    sys.path.insert(0, old_repo)
    from diffusion_factor_model.diffusion_factor_model import ConditionalTransformer, SequentialGaussianDiffusion

    return ConditionalTransformer, SequentialGaussianDiffusion


def old_diffusion(old_repo: str, H: int, sampling_timesteps: int = 20):
    CT, SGD = old_modules(old_repo)
    net = CT(seq_len=H, dim=256, depth=8, heads=4, ff_mult=2, dropout=0.1)
    return SGD(net, seq_len=H, timesteps=200, sampling_timesteps=sampling_timesteps, objective="pred_x0").to(DEV)


def bench_old_train(old_repo: str, H: int, B: int) -> dict:
    d = old_diffusion(old_repo, H).train()
    opt = torch.optim.AdamW(d.parameters(), lr=1e-4)
    x = torch.randn(B, H, device=DEV)

    def step():
        with torch.autocast("cuda", dtype=BF16):
            loss = d(x)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    t = timed(step)
    return {"s_per_step": t, "loss_terms_per_s": B / t, "peak_gib": peak_mem(step)}


def bench_old_sample(old_repo: str, H: int, n: int, positions: int = 4) -> dict:
    """Old sampler cost does not depend on the position; time a few positions and scale by H."""
    d = old_diffusion(old_repo, H).eval()
    seqs = torch.zeros(n, H, device=DEV)

    def run():
        with torch.inference_mode(), torch.autocast("cuda", dtype=BF16):
            for pos in range(positions):
                d._ddim_step(seqs, pos)

    t = timed(run, reps=1, warmup=1)
    return {"s_total_estimated": t / positions * H, "model_calls_per_position": 19, "batch": n}


def profile_kernels() -> dict:
    m = new_model().train()
    x0 = torch.randn(64, 128, 1, device=DEV)
    sched = CosineSchedule()

    def step():
        with torch.autocast("cuda", dtype=BF16):
            diffusion_loss(m, sched, x0, "v").backward()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    avgs = prof.key_averages()
    names = [e.key for e in avgs]
    attn = sorted({n for n in names if any(s in n.lower() for s in ("flex", "flash", "triton", "sdpa", "efficient"))})
    syncs = sum(e.count for e in avgs if e.key in ("cudaStreamSynchronize", "cudaDeviceSynchronize"))
    dtoh = sum(e.count for e in avgs if "DtoH" in e.key or e.key == "aten::item")
    return {"attention_kernels": attn[:12], "explicit_syncs_in_step": syncs, "dtoh_or_item_in_step": dtoh}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old_repo", default=None)
    p.add_argument("--out", default="benchmark.json")
    a = p.parse_args()
    torch.manual_seed(0)
    res: dict = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}

    def save():
        Path(a.out).write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), flush=True)

    res["profile"] = profile_kernels()
    save()
    for H, B in ((32, 256), (500, 64)):
        res[f"new_train_H{H}_B{B}_K1"] = bench_new_train(H, B, 1)
        res[f"new_train_H{H}_B{B}_K4"] = bench_new_train(H, B, 4)
        if a.old_repo:
            res[f"old_train_H{H}_B{B}"] = bench_old_train(a.old_repo, H, B)
        save()
    for H in (32, 500):
        res[f"new_sample_H{H}_n1024_steps20_eager_fp32"] = bench_new_sample(H, 1024, 20, False, None)
        res[f"new_sample_H{H}_n1024_steps20_compiled_bf16"] = bench_new_sample(H, 1024, 20, True, BF16)
        res[f"new_sample_H{H}_n1024_steps20_compiled_fp32"] = bench_new_sample(H, 1024, 20, True, None)
        if a.old_repo:
            res[f"old_sample_H{H}_n1024_S20"] = bench_old_sample(a.old_repo, H, 1024)
        save()


if __name__ == "__main__":
    main()
