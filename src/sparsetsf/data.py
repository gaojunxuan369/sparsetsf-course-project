"""Small deterministic data utilities used by smoke tests and later loaders."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset


def synthetic_windows(
    samples: int, seq_len: int, pred_len: int, channels: int, seed: int
) -> tuple[Tensor, Tensor]:
    """Create periodic trend windows shaped ``(N, T, C)`` for smoke tests."""
    generator = torch.Generator().manual_seed(seed)
    total = seq_len + pred_len
    time = torch.arange(total, dtype=torch.float32)
    base = torch.sin(time / 3.0) + 0.01 * time
    values = base.repeat(samples, channels, 1).permute(0, 2, 1)
    values += 0.02 * torch.randn(samples, total, channels, generator=generator)
    return values[:, :seq_len], values[:, seq_len:]


def batches(
    inputs: Tensor, targets: Tensor, batch_size: int
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield contiguous mini-batches without hidden shuffling."""
    for start in range(0, len(inputs), batch_size):
        stop = start + batch_size
        yield inputs[start:stop], targets[start:stop]


class ETTWindowDataset(Dataset[tuple[Tensor, Tensor]]):
    """Leakage-safe sliding windows for the official ETT hourly split."""

    def __init__(
        self,
        path: Path,
        split: str,
        seq_len: int,
        pred_len: int,
        dataset: str = "ETTh1",
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        frame = pd.read_csv(path)
        values = frame.iloc[:, 1:].to_numpy(dtype="float32")
        if dataset.lower() == "electricity":
            train_size = int(len(values) * 0.7)
            test_size = int(len(values) * 0.2)
            boundaries = (train_size, len(values) - train_size - test_size, test_size)
        elif dataset == "ETTh1":
            boundaries = (12 * 30 * 24, 4 * 30 * 24, 4 * 30 * 24)
        else:
            raise ValueError(f"Unknown dataset: {dataset}")
        train_end = boundaries[0]
        split_starts = {
            "train": 0,
            "val": train_end - seq_len,
            "test": train_end + boundaries[1] - seq_len,
        }
        split_ends = {
            "train": train_end,
            "val": train_end + boundaries[1],
            "test": train_end + boundaries[1] + boundaries[2],
        }
        mean = values[:train_end].mean(axis=0)
        std = values[:train_end].std(axis=0)
        normalized = (values - mean) / (std + 1e-8)
        start = split_starts[split]
        end = split_ends[split]
        self.values = torch.from_numpy(normalized[start:end])
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self) -> int:
        """Return the number of windows in this split."""
        return max(0, len(self.values) - self.seq_len - self.pred_len + 1)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return one input and future window."""
        end = index + self.seq_len
        return self.values[index:end], self.values[end : end + self.pred_len]
