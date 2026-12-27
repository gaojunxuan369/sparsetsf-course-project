"""Forecasting metrics with explicit numpy-free tensor contracts."""

import torch
from torch import Tensor


def mse(predictions: Tensor, targets: Tensor) -> float:
    """Return mean squared error over all forecast values."""
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same shape")
    return float(torch.mean((predictions - targets) ** 2).item())


def mae(predictions: Tensor, targets: Tensor) -> float:
    """Return mean absolute error over all forecast values."""
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same shape")
    return float(torch.mean(torch.abs(predictions - targets)).item())
