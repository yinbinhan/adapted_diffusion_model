import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_train_then_sample(tmp_path):
    data = tmp_path / "data.npy"
    np.save(data, np.random.default_rng(0).standard_normal((24, 6)))
    run = tmp_path / "run"
    train = [sys.executable, str(ROOT / "scripts" / "train.py"), "--set", f"train.data_path={data}",
             f"train.run_dir={run}", "model.dim=32", "model.depth=2", "model.heads=2", "model.attention=sdpa",
             "train.precision=fp32", "train.batch_size=8", "train.max_steps=4", "train.warmup_steps=1",
             "train.log_every=2", "train.ckpt_every=4"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    subprocess.run(train, check=True, env=env)
    ckpt = run / "checkpoints" / "latest.pt"
    assert ckpt.exists()
    out = tmp_path / "s.npy"
    sample = [sys.executable, str(ROOT / "scripts" / "sample.py"), "--ckpt", str(ckpt), "--out", str(out),
              "--num_samples", "5", "--batch_size", "3", "--steps", "3"]
    subprocess.run(sample, check=True, env=env)
    assert np.load(out).shape == (5, 6)
    out2 = tmp_path / "p.npy"
    subprocess.run(sample[:4] + ["--out", str(out2), "--num_samples", "4", "--steps", "2",
                                  "--prefix_path", str(data), "--prefix_len", "2", "--horizon", "7"],
                   check=True, env=env)
    s = np.load(out2)
    assert s.shape == (4, 9)
    np.testing.assert_allclose(s[:, :2], np.load(data)[:4, :2], rtol=1e-5, atol=1e-5)
    meta = json.loads(Path(str(out2) + ".json").read_text())
    assert meta["weights"] == "ema" and meta["prefix_len"] == 2
