import numpy as np
import pytest
import torch

from adseq.data import Normalizer, file_sha256, load_sequences


def test_load_shapes(tmp_path):
    p2, p3 = tmp_path / "a.npy", tmp_path / "b.npy"
    np.save(p2, np.random.randn(10, 6))
    np.save(p3, np.random.randn(10, 6, 2))
    assert load_sequences(p2).shape == (10, 6, 1)
    assert load_sequences(p3, num_samples=4).shape == (4, 6, 2)
    with pytest.raises(ValueError):
        load_sequences(p2, num_samples=11)
    with pytest.raises(ValueError):
        load_sequences(p2, num_samples=-1)
    np.save(tmp_path / "c.npy", np.zeros(5))
    with pytest.raises(ValueError):
        load_sequences(tmp_path / "c.npy")
    assert len(file_sha256(p2)) == 64


@pytest.mark.parametrize("mode", Normalizer.MODES)
def test_normalizer_round_trip(mode):
    x = torch.randn(50, 8, 2) * 3 + 1
    n = Normalizer(mode).fit(x)
    z = n.transform(x)
    torch.testing.assert_close(n.inverse(z), x, rtol=1e-5, atol=1e-5)
    m = Normalizer.from_state_dict(n.state_dict())
    torch.testing.assert_close(m.transform(x), z)
    if mode == "global":
        torch.testing.assert_close(z.mean(dim=(0, 1)), torch.zeros(2), atol=1e-5, rtol=0)
        longer = torch.randn(4, 20, 2)  # global statistics apply to any length
        assert n.transform(longer).shape == longer.shape


def test_per_position_rejects_longer_sequences():
    n = Normalizer("per_position").fit(torch.randn(20, 5, 1))
    with pytest.raises(ValueError):
        n.transform(torch.randn(2, 6, 1))


def test_constant_feature_and_errors():
    x = torch.ones(10, 4, 1)
    assert torch.isfinite(Normalizer("global").fit(x).transform(x)).all()
    with pytest.raises(ValueError):
        Normalizer("minmax")
    with pytest.raises(RuntimeError):
        Normalizer("global").transform(x)
    with pytest.raises(ValueError):
        Normalizer("per_position").fit(torch.randn(1, 4, 1))  # one sample: undefined std
