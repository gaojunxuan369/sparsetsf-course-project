"""Lightweight forecasting baselines for the controlled comparison."""

import torch
from torch import Tensor, nn


class LinearBaseline(nn.Module):
    """Per-channel linear map from the input window to the horizon."""

    def __init__(self, seq_len: int, pred_len: int) -> None:
        super().__init__()
        self.linear = nn.Linear(seq_len, pred_len)
        nn.init.constant_(self.linear.weight, 1 / seq_len)

    def forward(self, values: Tensor) -> Tensor:
        """Forecast values shaped ``(batch, sequence, channels)``."""
        return self.linear(values.transpose(1, 2)).transpose(1, 2)


class DLinearBaseline(nn.Module):
    """DLinear-style seasonal/trend decomposition with channel sharing."""

    def __init__(self, seq_len: int, pred_len: int, kernel_size: int = 25) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.seasonal = nn.Linear(seq_len, pred_len)
        self.trend = nn.Linear(seq_len, pred_len)

    def forward(self, values: Tensor) -> Tensor:
        """Forecast after moving-average decomposition."""
        if self.kernel_size > values.shape[1]:
            raise ValueError("kernel_size cannot exceed sequence length")
        transposed = values.transpose(1, 2)
        padding = (self.kernel_size - 1) // 2
        padded = torch.cat(
            [
                transposed[:, :, :1].repeat(1, 1, padding),
                transposed,
                transposed[:, :, -1:].repeat(1, 1, padding),
            ],
            dim=2,
        )
        trend = torch.nn.functional.avg_pool1d(padded, self.kernel_size, stride=1)
        seasonal = transposed - trend
        output = self.seasonal(seasonal) + self.trend(trend)
        return output.transpose(1, 2)


class PatchTSTBaseline(nn.Module):
    """Official channel-independent PatchTST backbone with shared head."""

    def __init__(self, seq_len: int, pred_len: int, channels: int) -> None:
        super().__init__()
        from sparsetsf.vendor.patchtst_backbone import PatchTST_backbone

        self.backbone = PatchTST_backbone(
            c_in=channels,
            context_window=seq_len,
            target_window=pred_len,
            patch_len=16,
            stride=8,
            n_layers=3,
            d_model=128,
            n_heads=16,
            d_ff=256,
            dropout=0.2,
            fc_dropout=0.2,
            head_dropout=0,
            padding_patch="end",
            revin=True,
            affine=False,
        )

    def forward(self, values: Tensor) -> Tensor:
        """Forecast a (batch, time, channels) tensor."""
        return self.backbone(values.transpose(1, 2)).transpose(1, 2)


def build_model(
    name: str, seq_len: int, pred_len: int, channels: int, period_len: int
) -> nn.Module:
    """Build a named model with the shared experiment contract."""
    from sparsetsf.models import SparseTSF

    if name == "sparsetsf":
        return SparseTSF(seq_len, pred_len, channels, period_len)
    if name == "adaptive_state":
        from sparsetsf.adaptive_model import AdaptiveSparseTSF

        return AdaptiveSparseTSF(seq_len, pred_len, channels, period_len)
    if name == "adaptive_scaled":
        from sparsetsf.adaptive_model import AdaptiveScaledSparseTSF

        return AdaptiveScaledSparseTSF(seq_len, pred_len, channels, period_len)
    if name == "adaptive_horizon":
        from sparsetsf.adaptive_model import AdaptiveHorizonSparseTSF

        return AdaptiveHorizonSparseTSF(seq_len, pred_len, channels, period_len)
    if name == "adaptive_centered":
        from sparsetsf.adaptive_model import AdaptiveCenteredSparseTSF

        return AdaptiveCenteredSparseTSF(seq_len, pred_len, channels, period_len)
    if name == "linear":
        return LinearBaseline(seq_len, pred_len)
    if name == "dlinear":
        return DLinearBaseline(seq_len, pred_len)
    if name == "patchtst":
        return PatchTSTBaseline(seq_len, pred_len, channels)
    raise ValueError(f"Unknown model: {name}")
