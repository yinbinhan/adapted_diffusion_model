# Sequential Diffusion Model

Official implementation of the paper: [Diffusion Models for Adaptive Sequential Data Generation](https://arxiv.org/abs/2606.06007)

This repository builds upon [diffusion factor model](https://github.com/xymmmm00/diffusion_factor_model).

Generates sequences $x = (x^1, \dots, x^H)$ one element at a time, each element conditioned on the elements before it.

## Install

```bash
pip install -e .            # torch >= 2.5
pip install -e ".[dev]"     # tests, lint, type check
```

## Data

A `.npy` array of shape `(N, H)` or `(N, H, d)`. Synthetic examples:

```bash
python scripts/make_synthetic.py gp   --out data/gp.npy   --n 2048 --length 32
python scripts/make_synthetic.py arma --out data/arma.npy --n 2048 --length 500
```

## Train

```bash
python scripts/train.py --config configs/gp32.yaml
python scripts/train.py --config configs/gp32.yaml --set train.max_steps=5000 model.window=8
python scripts/train.py --config configs/gp32.yaml --resume runs/gp32/checkpoints/latest.pt
accelerate launch scripts/train.py --config configs/gp32.yaml      # multi-GPU
```

Outputs go to `train.run_dir`: `config.yaml`, `meta.json`, `metrics.jsonl`, `checkpoints/`.

## Sample

```bash
python scripts/sample.py --ckpt runs/gp32/checkpoints/latest.pt --out samples.npy --num_samples 2048
python scripts/sample.py --ckpt ... --out cond.npy --prefix_path data/gp.npy --prefix_len 16 --horizon 16
```

Options: `--steps`, `--solver` (`dpmpp2m` or `ddim`), `--eta` (`ddim` only), `--horizon`, `--raw_weights`,
`--fp32`, `--no_compile`.

From Python:

```python
from adseq.generate import generate
from adseq.trainer import load_model

model, schedule, normalizer, cfg = load_model("runs/gp32/checkpoints/latest.pt", device="cuda")
x = generate(model, schedule, cfg.diffusion.parameterization, horizon=64, batch_size=512, steps=50)
x = normalizer.inverse(x)
```

## Configuration

`configs/*.yaml` has four sections; override any field with `--set section.key=value`.

| Section | Main fields |
|---|---|
| `model` | `d_in`, `dim`, `depth`, `heads`, `ff_mult`, `window`, `attention` (`auto`/`flex`/`sdpa`) |
| `diffusion` | `schedule` (`cosine`, `ou`), `parameterization` (`v`, `eps`, `x0`), `loss_weight` |
| `train` | `data_path`, `normalization` (`global`, `per_position`, `none`), `batch_size` (per process), `noise_samples`, `lr`, `warmup_steps`, `max_steps`, `grad_accum`, `ema_decay`, `precision` (`bf16`, `fp16`, `fp32`) |
| `sample` | `num_samples`, `steps`, `solver`, `eta`, `horizon`, `prefix_path`, `prefix_len`, `use_ema` |

## Tests

```bash
pytest
pytest -m "slow or gpu"
python benchmarks/benchmark.py
```

## Citation

If you find this code useful, please cite:

```bibtex
@article{cao2026diffusion,
  title={Diffusion Models for Adaptive Sequential Data Generation},
  author={Cao, Haoyang and Chen, Minshuo and Han, Yinbin and Xu, Renyuan},
  journal={arXiv preprint arXiv:2606.06007},
  year={2026}
}
```
