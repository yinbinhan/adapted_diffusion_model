import numpy as np
import pytest

from adseq.metrics import acf, acf_relative_error, covariance_relative_error


def test_acf_of_ar1():
    rng = np.random.default_rng(0)
    phi, n, H = 0.7, 4000, 200
    x = np.zeros((n, H))
    x[:, 0] = rng.standard_normal(n) / np.sqrt(1 - phi**2)
    for t in range(1, H):
        x[:, t] = phi * x[:, t - 1] + rng.standard_normal(n)
    est = acf(x, 5)
    truth = phi ** np.arange(1, 6)
    assert acf_relative_error(est, truth) < 0.02
    with pytest.raises(ValueError):
        acf(x, H)


def test_covariance_error():
    rng = np.random.default_rng(1)
    S = np.array([[1.0, 0.5], [0.5, 2.0]])
    x = rng.multivariate_normal([0, 0], S, size=100_000)
    assert covariance_relative_error(x, S) < 0.02
