"""Verify the selected state-only model and checkpoint-compatible behavior."""

import torch

from sparsetsf.adaptive_model import AdaptiveSparseTSF
from sparsetsf.models import SparseTSF


def test_initialization_and_gradients():
    x = torch.randn(2, 96, 3)
    torch.manual_seed(42)
    base = SparseTSF(96, 48, 3, 24)
    torch.manual_seed(42)
    model = AdaptiveSparseTSF(96, 48, 3, 24)
    torch.testing.assert_close(model(x), base(x))
    assert (
        sum(p.numel() for p in model.parameters())
        == sum(p.numel() for p in base.parameters()) + 7
    )
    model(x).square().mean().backward()
    assert model.temporal_gate.weight.grad.abs().sum() > 0
