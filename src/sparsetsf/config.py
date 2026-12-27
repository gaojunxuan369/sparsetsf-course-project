"""Configuration loading for reproducible experiments."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated experiment settings used by the smoke runner."""

    experiment_name: str
    seq_len: int
    pred_len: int
    period_len: int
    channels: int
    model_type: str
    hidden_dim: int
    batch_size: int
    epochs: int
    learning_rate: float
    seed: int
    device: str = "auto"

    @classmethod
    def from_yaml(cls, path: Path) -> "ExperimentConfig":
        """Load and validate one YAML configuration."""
        with path.open(encoding="utf-8") as handle:
            values: dict[str, Any] = yaml.safe_load(handle)
        required = {field.name for field in cls.__dataclass_fields__.values()}
        missing = required - values.keys() - {"device"}
        if missing:
            raise ValueError(f"Missing configuration keys: {sorted(missing)}")
        if values["seq_len"] % values["period_len"] != 0:
            raise ValueError("seq_len must be divisible by period_len")
        if values["pred_len"] % values["period_len"] != 0:
            raise ValueError("pred_len must be divisible by period_len")
        if values["model_type"] not in {"linear", "mlp"}:
            raise ValueError("model_type must be 'linear' or 'mlp'")
        return cls(**{key: values[key] for key in required if key in values})
