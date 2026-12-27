"""SparseTSF model adapted from the official Apache-2.0 implementation."""

from torch import Tensor, nn


class SparseTSF(nn.Module):
    """Cross-period sparse forecaster from Lin et al. (ICML 2024)."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int,
        period_len: int,
        model_type: str = "linear",
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if model_type not in {"linear", "mlp"}:
            raise ValueError("model_type must be 'linear' or 'mlp'")
        if seq_len % period_len or pred_len % period_len:
            raise ValueError("sequence and prediction lengths must be divisible")
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.period_len = period_len
        input_segments = seq_len // period_len
        output_segments = pred_len // period_len
        self.smoothing = nn.Conv1d(
            1,
            1,
            kernel_size=1 + 2 * (period_len // 2),
            padding=period_len // 2,
            padding_mode="zeros",
            bias=False,
        )
        if model_type == "linear":
            self.forecaster = nn.Linear(input_segments, output_segments, bias=False)
        else:
            self.forecaster = nn.Sequential(
                nn.Linear(input_segments, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_segments),
            )

    def forward(self, values: Tensor) -> Tensor:
        """Forecast values shaped ``(batch, sequence, channels)``."""
        if values.ndim != 3 or values.shape[1:] != (self.seq_len, self.channels):
            expected = f"(batch, {self.seq_len}, {self.channels})"
            raise ValueError(f"Expected {expected}, got {tuple(values.shape)}")
        mean = values.mean(dim=1, keepdim=True)
        centered = (values - mean).permute(0, 2, 1)
        smoothed = self.smoothing(centered.reshape(-1, 1, self.seq_len))
        centered = centered + smoothed.reshape(-1, self.channels, self.seq_len)
        segments = centered.reshape(
            -1, self.seq_len // self.period_len, self.period_len
        )
        segments = segments.permute(0, 2, 1)
        forecast = self.forecaster(segments)
        forecast = forecast.permute(0, 2, 1).reshape(
            values.shape[0], self.channels, self.pred_len
        )
        return forecast.permute(0, 2, 1) + mean
