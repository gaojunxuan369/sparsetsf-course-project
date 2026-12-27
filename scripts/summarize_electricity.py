"""Verify and aggregate all Electricity light-model experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

MODELS = ("sparsetsf", "linear", "dlinear")
HORIZONS = (96, 192, 336, 720)
SEEDS = (42, 3407, 2026)
# SparseTSF, ICML 2024, Table 2, Electricity, MSE.
PAPER = {
    "sparsetsf": (0.138, 0.146, 0.164, 0.203),
    "dlinear": (0.140, 0.153, 0.169, 0.203),
}


def main() -> None:
    """Require every planned seed, validate logs, and write report artifacts."""
    raw = Path("results/raw")
    frames = [pd.read_csv(raw / f"electricity_{model}_formal.csv") for model in MODELS]
    results = pd.concat(frames, ignore_index=True)
    keys = ["model", "pred_len", "seed"]
    expected = {
        (model, horizon, seed)
        for model in MODELS
        for horizon in HORIZONS
        for seed in SEEDS
    }
    if (
        results.duplicated(keys).any()
        or set(results[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError(
            "The 36 unique seed runs are required before final aggregation"
        )
    records = []
    for row in results.itertuples(index=False):
        stem = f"electricity_h{row.pred_len}_{row.model}_s{row.seed}"
        log_path = raw / "logs" / f"{stem}.csv"
        config_path = Path(f"configs/electricity_{row.model}_{row.pred_len}.yaml")
        log = pd.read_csv(log_path)
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not 1 <= len(log) <= config["epochs"]:
            raise ValueError(f"Invalid epoch count: {log_path}")
        if list(log.epoch) != list(range(1, len(log) + 1)):
            raise ValueError(f"Incomplete epoch sequence: {log_path}")
        if not np.isfinite(log[["train_loss", "val_loss"]].to_numpy()).all():
            raise ValueError(f"Nonfinite loss: {log_path}")
        best = log.loc[log.val_loss.idxmin()]
        records.append(
            {
                "model": row.model,
                "pred_len": row.pred_len,
                "seed": row.seed,
                "epochs_run": len(log),
                "best_epoch": int(best.epoch),
                "best_val_loss": best.val_loss,
                "config": str(config_path),
                "log": str(log_path),
            }
        )
    audit = pd.DataFrame(records)
    results = results.merge(audit, on=keys, validate="one_to_one")
    results.to_csv(raw / "electricity_formal_verified.csv", index=False)
    summary = results.groupby(keys[:2], as_index=False).agg(
        seeds=("seed", "nunique"),
        mse_mean=("mse", "mean"),
        mse_std=("mse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        train_seconds_mean=("train_seconds", "mean"),
        parameters=("parameters", "first"),
        epochs_mean=("epochs_run", "mean"),
    )
    summary["paper_mse"] = [
        PAPER.get(row.model, (np.nan,) * 4)[HORIZONS.index(row.pred_len)]
        for row in summary.itertuples()
    ]
    summary["delta_mse"] = summary.mse_mean - summary.paper_mse
    summary["relative_delta_pct"] = 100 * summary.delta_mse / summary.paper_mse
    summary.to_csv(raw / "electricity_formal_summary.csv", index=False)
    figure_dir = Path("results/figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    colors = {"sparsetsf": "#147d64", "linear": "#c77b20", "dlinear": "#365e9a"}
    labels = {"sparsetsf": "SparseTSF", "linear": "Linear", "dlinear": "DLinear"}
    for axis, metric in zip(axes, ("mse", "mae"), strict=True):
        for model, group in summary.groupby("model"):
            axis.errorbar(
                group.pred_len,
                group[f"{metric}_mean"],
                yerr=group[f"{metric}_std"],
                marker="o",
                capsize=3,
                color=colors[model],
                label=labels[model],
            )
            if metric == "mse" and model in PAPER:
                axis.plot(
                    HORIZONS,
                    PAPER[model],
                    "--",
                    color=colors[model],
                    alpha=0.6,
                    label=f"Paper {labels[model]}",
                )
        axis.set(
            xlabel="Prediction length (hours)", ylabel=metric.upper(), xticks=HORIZONS
        )
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle("Electricity | Three-seed evaluation")
    fig.savefig(figure_dir / "electricity_formal_comparison.png", dpi=200)
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
