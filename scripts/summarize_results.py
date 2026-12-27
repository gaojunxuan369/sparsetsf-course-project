"""Aggregate raw multi-seed metrics into a report-ready CSV."""

from pathlib import Path

import pandas as pd


def main() -> None:
    """Summarize one raw result file."""
    raw_path = Path("results/raw/etth1_smoke.csv")
    output_path = Path("results/raw/etth1_smoke_summary.csv")
    frame = pd.read_csv(raw_path)
    summary = frame.groupby("model", as_index=False).agg(
        seeds=("seed", "nunique"),
        mse_mean=("mse", "mean"),
        mse_std=("mse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        train_seconds_mean=("train_seconds", "mean"),
        parameters=("parameters", "first"),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
