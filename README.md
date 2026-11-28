# Sequential Diffusion Model

Official implementation of the paper: [Diffusion Models for Adaptive Sequential Data Generation](https://arxiv.org/abs/2606.06007)

This repository builds upon [diffusion factor model](https://github.com/xymmmm00/diffusion_factor_model).

The model generates a sequence $x = (x^1, \dots, x^H)$ one element at a time. Element $x^h$ is drawn
by a reverse diffusion whose denoiser conditions on the already generated history $x^{[1:h)}$, so each
generated value depends only on the past. One causal transformer parameterizes the denoisers of all
positions.

- **Training** evaluates every position of a sequence in one forward pass: clean history tokens and
  one noisy token per position, with an attention mask that lets the noisy token of position $h$ see
  only the clean tokens before $h$ (FlexAttention on GPU).
- **Generation** caches the keys and values of the clean history, so each denoising step processes a
  single token.
- Rotary position embeddings, no fixed sequence length; elements may be vectors ($x^h \in \mathbb{R}^d$).
- Optional history window: condition on the last $W$ elements only (`model.window`, off by default).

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

A run directory contains `config.yaml`, `meta.json` (command line, data path and SHA-256, git state),
`metrics.jsonl`, and `checkpoints/`. A checkpoint stores the model, EMA weights, optimizer, LR
schedule, normalization statistics, RNG state and configuration; it is sufficient to resume training or
to sample.

## Sample

```bash
python scripts/sample.py --ckpt runs/gp32/checkpoints/latest.pt --out samples.npy --num_samples 2048
python scripts/sample.py --ckpt ... --out cond.npy --prefix_path data/gp.npy --prefix_len 16 --horizon 16
```

Options: `--steps` (network evaluations per element), `--solver` (`dpmpp2m`, default: deterministic
second order; `ddim`), `--eta` (DDIM noise level: 0 deterministic, 1 stochastic), `--horizon`
(may exceed the training length), `--raw_weights` (instead of EMA), `--fp32` and `--no_compile` (on CUDA
the denoising step runs in bf16 as a compiled CUDA graph by default). Output is in data units.

From Python:

```python
from adseq.generate import generate
from adseq.trainer import load_model

model, schedule, normalizer, cfg = load_model("runs/gp32/checkpoints/latest.pt", device="cuda")
x = generate(model, schedule, cfg.diffusion.parameterization, horizon=64, batch_size=512, steps=50)
x = normalizer.inverse(x)
```

## Configuration

`configs/*.yaml` sets four sections; every field can be overridden with `--set section.key=value`.

| Section | Main fields |
|---|---|
| `model` | `d_in`, `dim`, `depth`, `heads`, `ff_mult`, `window`, `attention` (`auto`/`flex`/`sdpa`) |
| `diffusion` | `schedule` (`cosine`, `ou`), `parameterization` (`v`, `eps`, `x0`), `loss_weight` |
| `train` | `data_path`, `normalization` (`global`, `per_position`, `none`), `batch_size` (per process), `noise_samples`, `lr`, `warmup_steps`, `max_steps`, `grad_accum`, `ema_decay`, `precision` (`bf16`, `fp16`, `fp32`) |
| `sample` | `num_samples`, `steps`, `eta`, `horizon`, `prefix_path`, `prefix_len`, `use_ema` |

## Tests

```bash
pytest                     # fast CPU suite
pytest -m "slow or gpu"    # GPU checks, including a Gaussian-process test against the Bayes-optimal denoiser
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
