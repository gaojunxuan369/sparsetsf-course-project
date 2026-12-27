"""Aggregate completed main-matrix cells and expose pending seeds."""

from pathlib import Path

import pandas as pd


def main() -> None:
    """Combine ETTh1 and Electricity results and count missing seed runs."""
    raw = Path("results/raw")
    frames = []
    for dataset in ("etth1", "electricity"):
        paths = sorted(raw.glob(f"{dataset}_*_formal.csv"))
        if dataset == "etth1":
            paths.append(raw / "etth1_formal.csv")
        for path in paths:
            frame = pd.read_csv(path)
            frame["dataset"] = dataset
            frames.append(frame)
    results = pd.concat(frames, ignore_index=True)
    keys = ["dataset", "model", "pred_len", "seed"]
    if results.duplicated(keys).any():
        raise ValueError("Duplicate experiment keys in matrix results")
    summary = results.groupby(keys[:-1]).agg(
        seeds=("seed", "nunique"),
        mse_mean=("mse", "mean"),
        mse_std=("mse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        parameters=("parameters", "first"),
    )
    index = pd.MultiIndex.from_product(
        [
            ["etth1", "electricity"],
            ["sparsetsf", "linear", "dlinear", "patchtst"],
            [96, 192, 336, 720],
        ],
        names=keys[:-1],
    )
    summary = summary.reindex(index)
    summary["seeds"] = summary["seeds"].fillna(0).astype(int)
    summary["status"] = summary["seeds"].map(
        {0: "pending", 1: "partial", 2: "partial", 3: "complete"}
    )
    paper_values = {
        ("etth1", "sparsetsf"): (0.359, 0.397, 0.404, 0.417),
        ("etth1", "dlinear"): (0.374, 0.405, 0.429, 0.440),
        ("electricity", "sparsetsf"): (0.138, 0.146, 0.164, 0.203),
        ("electricity", "dlinear"): (0.140, 0.153, 0.169, 0.203),
    }
    horizons = (96, 192, 336, 720)
    summary["paper_mse"] = [
        paper_values.get((dataset, model), (float("nan"),) * 4)[horizons.index(horizon)]
        for dataset, model, horizon in summary.index
    ]
    summary["delta_mse"] = summary.mse_mean - summary.paper_mse
    summary.to_csv(raw / "main_matrix_summary.csv")
    print(f"Completed {len(results)} of 96 planned runs")


if __name__ == "__main__":
    main()
