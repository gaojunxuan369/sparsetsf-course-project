"""Inspect final state-gate multipliers on observed validation windows."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from sparsetsf.adaptive_model import AdaptiveSparseTSF
from sparsetsf.data import ETTWindowDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("results/raw/adaptive_train/formal")


@torch.no_grad()
def inspect(folder):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = AdaptiveSparseTSF(
        config["seq_len"], config["pred_len"], config["channels"], config["period_len"]
    )
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    dataset = ETTWindowDataset(
        Path(config["data_path"]),
        "val",
        config["seq_len"],
        config["pred_len"],
        config["dataset"],
    )
    indices = np.linspace(0, len(dataset) - 1, min(len(dataset), 48), dtype=int)
    captures = []

    def capture(_module, inputs, outputs):
        volatility = inputs[0][..., 0, 5].flatten()
        weights = (1 + 0.5 * outputs.tanh()).flatten(0, 1).squeeze(-1)
        captures.append((volatility, weights))

    handle = model.temporal_gate.register_forward_hook(capture)
    for chunk in np.array_split(indices, max(1, len(indices) // 8)):
        model(torch.stack([dataset[int(i)][0] for i in chunk]))
    handle.remove()
    volatility = torch.cat([v for v, _ in captures])
    weights = torch.cat([w for _, w in captures])
    bounds = torch.quantile(volatility, torch.tensor([0.25, 0.75]))
    groups = {
        "low volatility": volatility <= bounds[0],
        "high volatility": volatility >= bounds[1],
    }
    rows = []
    for label, mask in groups.items():
        mean = weights[mask].mean(0)
        for i, weight in enumerate(mean):
            rows.append(
                {
                    "dataset": config["dataset"].lower(),
                    "horizon": config["pred_len"],
                    "seed": config["seed"],
                    "state": label,
                    "history_age": len(mean) - 1 - i,
                    "multiplier": float(weight),
                    "windows_channels": int(mask.sum()),
                }
            )
    return rows


def main():
    torch.set_num_threads(2)
    records = []
    for folder in sorted(ROOT.glob("*/*_adaptive_state")):
        if (folder / "result.json").is_file() and folder.name.startswith(
            ("h96_", "h720_")
        ):
            records.extend(inspect(folder))
    if not records:
        return
    data = pd.DataFrame(records)
    data.to_csv(ROOT / "state_gate_diagnostics.csv", index=False)
    colors = {"low volatility": "#3569ad", "high volatility": "#c05a3c"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for row, dataset in enumerate(("etth1", "electricity")):
        for col, horizon in enumerate((96, 720)):
            ax = axes[row, col]
            subset = data[(data.dataset == dataset) & (data.horizon == horizon)]
            for state, group in subset.groupby("state"):
                mean = group.groupby("history_age").multiplier.mean()
                ax.plot(mean.index, mean, color=colors[state], label=state)
            ax.axhline(1, color="gray", lw=1)
            ax.set_title(
                f"{dataset.upper()} H={horizon}, {subset.seed.nunique()} seeds"
            )
            ax.set_xlabel("Historical cycle age (0 = latest)")
            ax.set_ylabel("Input multiplier")
            ax.grid(alpha=0.2)
            if not subset.empty:
                ax.legend()
    fig.savefig(ROOT / "state_gate_profiles.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
