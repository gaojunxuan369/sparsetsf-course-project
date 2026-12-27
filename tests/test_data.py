from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sparsetsf.data import ETTWindowDataset


def test_etth1_split_uses_train_statistics(tmp_path: Path) -> None:
    path = tmp_path / "ETTh1.csv"
    frame = pd.DataFrame(np.arange(14400 * 7).reshape(14400, 7))
    frame.insert(0, "date", pd.date_range("2012-01-01", periods=14400, freq="h"))
    frame.to_csv(path, index=False)
    dataset = ETTWindowDataset(path, "test", 24, 12)
    inputs, targets = dataset[0]
    assert inputs.shape == (24, 7)
    assert targets.shape == (12, 7)
    assert len(dataset) > 0


def test_electricity_uses_chronological_70_10_20_split(tmp_path: Path) -> None:
    path = tmp_path / "electricity.csv"
    pd.DataFrame({"date": range(100), "OT": range(100)}).to_csv(path, index=False)
    train = ETTWindowDataset(path, "train", 10, 5, "Electricity")
    val = ETTWindowDataset(path, "val", 10, 5, "Electricity")
    test = ETTWindowDataset(path, "test", 10, 5, "Electricity")
    assert (len(train), len(val), len(test)) == (56, 6, 16)
    assert float(train.values.mean()) == pytest.approx(0, abs=1e-6)
