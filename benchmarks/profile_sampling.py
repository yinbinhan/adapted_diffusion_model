"""Profile one generation call: host syncs, kernel launches, CPU vs GPU time per denoising step."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adseq.config import ModelConfig  # noqa: E402
from adseq.diffusion import CosineSchedule  # noqa: E402
from adseq.generate import generate  # noqa: E402
from adseq.model import CausalDenoiser  # noqa: E402


def main() -> None:
    m = CausalDenoiser(ModelConfig(dim=256, depth=8, heads=4, ff_mult=2)).cuda().eval()
    sched = CosineSchedule()
    H, steps, B = 8, 20, 1024

    def run(dtype, compile=False):
        generate(m, sched, "v", horizon=H, batch_size=B, steps=steps, device="cuda", autocast_dtype=dtype,
                 compile=compile)

    for compile in (False, True):
        for dtype in (None, torch.bfloat16):
            run(dtype, compile)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run(dtype, compile)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            print(f"compile={compile} dtype={dtype}: {1e3 * dt / (H * steps):.2f} ms per denoising call (B={B})",
                  flush=True)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        run(torch.bfloat16)
        torch.cuda.synchronize()
    avgs = prof.key_averages()
    calls = H * steps
    for key in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync", "cudaLaunchKernel",
                "aten::item", "aten::_local_scalar_dense"):
        n = sum(e.count for e in avgs if e.key == key)
        print(f"{key}: {n} total, {n / calls:.1f} per denoising call")
    print(avgs.table(sort_by="self_cpu_time_total", row_limit=15))


if __name__ == "__main__":
    main()
