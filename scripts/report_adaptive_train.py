"""Regenerate the active final-method paired summary and chart."""

import matplotlib
from run_adaptive_train import ROOT, summarize
from verify_adaptive_train import verify

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    frame = verify()
    summarize(ROOT / "formal")
    baseline = frame[frame.method == "SparseTSF"][
        ["dataset", "horizon", "seed", "mse", "mae"]
    ].rename(columns={"mse": "base_mse", "mae": "base_mae"})
    paired = frame.merge(
        baseline, on=["dataset", "horizon", "seed"], validate="many_to_one"
    )
    paired["mse_gain_pct"] = 100 * (1 - paired.mse / paired.base_mse)
    paired["mae_gain_pct"] = 100 * (1 - paired.mae / paired.base_mae)
    paired.to_csv(ROOT / "formal/paired_seeds.csv", index=False)
    summary = paired.groupby(["dataset", "horizon", "method"], as_index=False).agg(
        seeds=("seed", "nunique"),
        mse_mean=("mse", "mean"),
        mse_std=("mse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        base_mse=("base_mse", "mean"),
        base_mae=("base_mae", "mean"),
        win_seeds=("mse_gain_pct", lambda x: (x > 0).sum()),
        parameters=("parameters", "mean"),
        train_seconds=("train_seconds", "mean"),
    )
    summary["gain_pct"] = 100 * (1 - summary.mse_mean / summary.base_mse)
    summary.to_csv(ROOT / "formal/paired_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for dataset in ("etth1", "electricity"):
        rows = summary[
            (summary.dataset == dataset) & (summary.method == "adaptive_state")
        ]
        ax.plot(rows.horizon, rows.gain_pct, marker="o", label=dataset.upper())
    ax.axhline(0, color="gray", lw=1)
    ax.set_xticks((96, 192, 336, 720))
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Paired MSE reduction (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(ROOT / "formal/mse_gain_final.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
