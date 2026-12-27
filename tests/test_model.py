import pytest
import torch

from sparsetsf.metrics import mae, mse
from sparsetsf.models import SparseTSF


def test_sparse_tsf_returns_expected_shape() -> None:
    model = SparseTSF(24, 12, 2, 6)
    output = model(torch.randn(3, 24, 2))
    assert output.shape == (3, 12, 2)


def test_sparse_tsf_rejects_invalid_period() -> None:
    with pytest.raises(ValueError, match="divisible"):
        SparseTSF(25, 12, 2, 6)


def test_metrics_require_matching_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        mse(torch.zeros(2), torch.zeros(3))
    assert mae(torch.zeros(2), torch.ones(2)) == pytest.approx(1.0)
