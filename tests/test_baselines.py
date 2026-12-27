import torch

from sparsetsf.baselines import DLinearBaseline, LinearBaseline, PatchTSTBaseline


def test_baselines_return_forecast_shape() -> None:
    values = torch.randn(2, 24, 3)
    assert LinearBaseline(24, 12)(values).shape == (2, 12, 3)
    assert DLinearBaseline(24, 12, kernel_size=5)(values).shape == (2, 12, 3)


def test_patchtst_forward_and_backward() -> None:
    model = PatchTSTBaseline(96, 96, 3)
    result = model(torch.randn(2, 96, 3))
    assert result.shape == (2, 96, 3)
    result.square().mean().backward()
