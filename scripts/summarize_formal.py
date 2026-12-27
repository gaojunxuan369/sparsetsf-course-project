"""Aggregate formal ETTh1 runs and compare them with the paper table."""

from pathlib import Path

import pandas as pd

PAPER_MSE = {96: 0.359, 192: 0.397, 336: 0.404, 720: 0.417}


def main() -> None:
    """Write mean/std results and paper deltas."""
    raw = pd.read_csv("results/raw/etth1_formal.csv")
    summary = raw.groupby(["model", "pred_len"], as_index=False).agg(
        seeds=("seed", "nunique"),
        mse_mean=("mse", "mean"),
        mse_std=("mse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        train_seconds_mean=("train_seconds", "mean"),
        parameters=("parameters", "first"),
    )
    summary["paper_sparsetsf_mse"] = summary["pred_len"].map(PAPER_MSE)
    summary["delta_to_paper"] = summary["mse_mean"] - summary["paper_sparsetsf_mse"]
    output = Path("results/raw/etth1_formal_summary.csv")
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
