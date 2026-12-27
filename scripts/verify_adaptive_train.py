"""Verify final-model and reproduction-baseline evidence."""

import json
import math
from itertools import product
from pathlib import Path

import pandas as pd

ROOT = Path("results/raw/adaptive_train")
METHODS = ("SparseTSF", "adaptive_state")


def verify(root=ROOT):
    rows = []
    for path in sorted((root / "formal").glob("*/*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        folder = path.parent
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        reused = "checkpoint_source" in config
        checkpoint = Path(config["checkpoint_source"]) if reused else folder / "best.pt"
        log = checkpoint.parent / "epochs.csv"
        if not checkpoint.is_file() or not log.is_file():
            raise FileNotFoundError(f"Missing training evidence for {path}")
        if (config["seed"], config["pred_len"], config["method"]) != (
            result["seed"],
            result["horizon"],
            result["method"],
        ):
            raise ValueError(f"Metadata mismatch: {path}")
        if result["method"] not in METHODS:
            raise ValueError(f"Unexpected model: {path}")
        if not all(math.isfinite(result[k]) for k in ("mse", "mae", "train_seconds")):
            raise ValueError(f"Invalid metrics: {path}")
        epochs = len(pd.read_csv(log))
        if not 0 < epochs <= config["epochs"]:
            raise ValueError(f"Unexpected epochs: {path}")
        rows.append(
            {
                **result,
                "new_training": not reused,
                "epochs": epochs,
                "config_path": str(folder / "config.json"),
                "checkpoint_path": str(checkpoint),
                "epochs_path": str(log),
                "result_path": str(path),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No completed formal results")
    keys = ["dataset", "horizon", "seed", "method"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate experiment identity")
    expected = set(
        product(
            ("etth1", "electricity"), (96, 192, 336, 720), (42, 3407, 2026), METHODS
        )
    )
    observed = set(frame[keys].itertuples(index=False, name=None))
    if observed != expected:
        print(f"Matrix progress {len(observed & expected)}/{len(expected)}")
    else:
        print("Complete final experiment matrix: 48 records.")
    frame.to_csv(root / "manifest.csv", index=False)
    return frame


if __name__ == "__main__":
    verify()
