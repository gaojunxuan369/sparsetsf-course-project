"""Generate formal ETTh1 figures from raw multi-seed results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    """Create MSE and seed-variation figures."""
    summary = pd.read_csv("results/raw/etth1_formal_summary.csv")
    figure_dir = Path("results/figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for model, group in summary.groupby("model"):
        group = group.sort_values("pred_len")
        axis.errorbar(
            group["pred_len"],
            group["mse_mean"],
            yerr=group["mse_std"],
            marker="o",
            capsize=3,
            label=model,
        )
    paper = summary[summary["model"] == "sparsetsf"].sort_values("pred_len")
    axis.plot(
        paper["pred_len"], paper["paper_sparsetsf_mse"], "k--", label="paper SparseTSF"
    )
    axis.set_xlabel("Forecast horizon")
    axis.set_ylabel("MSE, lower is better")
    axis.set_xticks([96, 192, 336, 720])
    axis.legend()
    axis.set_title("ETTh1 formal protocol, mean ± standard deviation")
    figure.tight_layout()
    figure.savefig(figure_dir / "etth1_formal_mse_vs_horizon.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
