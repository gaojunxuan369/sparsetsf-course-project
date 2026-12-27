"""Create report figures directly from the aggregated result CSV."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    """Generate the ETTh1 MSE comparison figure."""
    summary = pd.read_csv("results/raw/etth1_smoke_summary.csv")
    figure_path = Path("results/figures/etth1_mse_comparison.png")
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar(summary["model"], summary["mse_mean"], yerr=summary["mse_std"], capsize=4)
    axis.set_ylabel("MSE, lower is better")
    axis.set_title("ETTh1 one-epoch smoke comparison")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=180)
    print(figure_path)


if __name__ == "__main__":
    main()
