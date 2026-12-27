"""Final state-aware SparseTSF with a seven-parameter shared temporal gate."""

import torch
from torch import Tensor, nn

from sparsetsf.models import SparseTSF


class AdaptiveSparseTSF(SparseTSF):
    """Condition cross-period history on observed state."""

    def __init__(self, seq_len, pred_len, channels, period_len):
        super().__init__(seq_len, pred_len, channels, period_len)
        if seq_len // period_len < 4:
            raise ValueError("At least four historical periods are required")
        self.temporal_gate = nn.Linear(6, 1)
        nn.init.zeros_(self.temporal_gate.weight)
        nn.init.zeros_(self.temporal_gate.bias)

    def forward(self, values: Tensor) -> Tensor:
        return self._forward_with_scale(values, 1.0)

    def _forward_with_scale(
        self,
        values: Tensor,
        correction_scale: Tensor | float,
        horizon_scale: Tensor | None = None,
        center_gate: bool = False,
    ) -> Tensor:
        if values.ndim != 3 or values.shape[1:] != (self.seq_len, self.channels):
            raise ValueError("Unexpected input shape")
        p = self.period_len
        n, m = self.seq_len // p, self.pred_len // p
        average = values.mean(1, keepdim=True)
        centered = (values - average).transpose(1, 2).contiguous()
        smooth = self.smoothing(centered.reshape(-1, 1, self.seq_len))
        periods = (centered + smooth.reshape_as(centered)).reshape(
            -1, self.channels, n, p
        )
        sequence = periods.transpose(-1, -2)
        base = self.forecaster(sequence).transpose(-1, -2)

        # Derive the six history-state features from the observed window only.
        means = periods.mean(-1)
        scale = centered.square().mean(-1).add(0.01).sqrt()
        recent = means[..., -1]
        trend = (recent - means[..., -4]) / scale
        volatility = periods[..., -4:, :].std(dim=(-2, -1)) / scale
        age = torch.linspace(0, 1, n, device=values.device, dtype=values.dtype)
        distance = (means - recent[..., None]) / scale[..., None]
        shape_distance = (periods - periods[..., -1:, :]).square().mean(-1).add(
            1e-6
        ).sqrt() / scale[..., None]
        features = torch.stack(
            (
                age.expand_as(means),
                distance,
                shape_distance,
                means / scale[..., None],
                trend[..., None].expand_as(means),
                volatility[..., None].expand_as(means),
            ),
            -1,
        )
        gate = 0.5 * torch.tanh(self.temporal_gate(features))
        if center_gate:
            gate = gate - gate.mean(dim=-2, keepdim=True)
        correction = self.forecaster(sequence * gate[..., 0].unsqueeze(-2))
        correction = correction.transpose(-1, -2)
        if horizon_scale is not None:
            correction = correction * horizon_scale.reshape(1, 1, m, 1)
        base = base + correction_scale * correction
        return base.reshape(-1, self.channels, m * p).transpose(1, 2) + average


class AdaptiveScaledSparseTSF(AdaptiveSparseTSF):
    """Adaptive SparseTSF with a learnable conservative residual scale.

    The scale starts at 0.1 so the model initially stays close to SparseTSF
    and can increase the adaptive correction only when validation loss supports
    it. This is an exploratory variant and is separate from the frozen model.
    """

    def __init__(self, seq_len, pred_len, channels, period_len, initial_scale=0.1):
        super().__init__(seq_len, pred_len, channels, period_len)
        self.residual_scale = nn.Parameter(torch.tensor(float(initial_scale)))

    def forward(self, values: Tensor) -> Tensor:
        scale = torch.clamp(self.residual_scale, min=0.0, max=1.0)
        return self._forward_with_scale(values, scale)


class AdaptiveHorizonSparseTSF(AdaptiveSparseTSF):
    """Adaptive SparseTSF with a learned correction strength per horizon block."""

    def __init__(self, seq_len, pred_len, channels, period_len):
        super().__init__(seq_len, pred_len, channels, period_len)
        self.horizon_scale = nn.Parameter(torch.ones(pred_len // period_len))

    def forward(self, values: Tensor) -> Tensor:
        scale = torch.clamp(self.horizon_scale, min=0.0, max=1.5)
        return self._forward_with_scale(values, 1.0, scale)


class AdaptiveCenteredSparseTSF(AdaptiveSparseTSF):
    """Adaptive SparseTSF whose gate expresses relative period preference."""

    def forward(self, values: Tensor) -> Tensor:
        return self._forward_with_scale(values, 1.0, center_gate=True)
