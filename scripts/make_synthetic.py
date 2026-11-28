"""Write synthetic training data as ``.npy`` of shape (N, H).

    python scripts/make_synthetic.py gp   --out data/gp.npy   --n 2048 --length 32 --ell 4 --nu 0.8
    python scripts/make_synthetic.py arma --out data/arma.npy --n 2048 --length 500 --ar 0.9 -0.01 --ma 0.1 0.1

``gp``: zero-mean Gaussian process with covariance ``exp(-|i - j|^nu / ell)``.
``arma``: ARMA(p, q) driven by standard normal innovations, after a burn-in of 500 steps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def gp(n: int, length: int, ell: float, nu: float, rng: np.random.Generator) -> np.ndarray:
    i = np.arange(length)
    cov = np.exp(-np.abs(i[:, None] - i[None, :]) ** nu / ell) + 1e-9 * np.eye(length)
    return rng.standard_normal((n, length)) @ np.linalg.cholesky(cov).T


def arma(n: int, length: int, ar: list[float], ma: list[float], rng: np.random.Generator,
         burn_in: int = 500) -> np.ndarray:
    total = length + burn_in
    e = rng.standard_normal((n, total))
    x = np.zeros((n, total))
    for t in range(total):
        acc = e[:, t].copy()
        for k, phi in enumerate(ar, start=1):
            if t - k >= 0:
                acc += phi * x[:, t - k]
        for k, theta in enumerate(ma, start=1):
            if t - k >= 0:
                acc += theta * e[:, t - k]
        x[:, t] = acc
    return x[:, burn_in:]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["gp", "arma"])
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--ell", type=float, default=4.0)
    p.add_argument("--nu", type=float, default=0.8)
    p.add_argument("--ar", type=float, nargs="*", default=[0.9, -0.01])
    p.add_argument("--ma", type=float, nargs="*", default=[0.1, 0.1])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    x = gp(a.n, a.length, a.ell, a.nu, rng) if a.kind == "gp" else arma(a.n, a.length, a.ar, a.ma, rng)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, x.astype(np.float32))


if __name__ == "__main__":
    main()
