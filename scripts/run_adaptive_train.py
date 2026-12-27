"""Train the final state-aware SparseTSF and its original baseline."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import Subset

from sparsetsf.baselines import build_model
from sparsetsf.data import ETTWindowDataset
from sparsetsf.seed import seed_everything
from sparsetsf.trainer import fit_and_evaluate

METHODS = ("SparseTSF", "adaptive_state")
ROOT = Path("results/raw/adaptive_train")


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def summarize(root):
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(root.glob("*/*/result.json"))
    ]
    if not records:
        return
    rows = pd.DataFrame(records)
    rows.to_csv(root / "all_seeds.csv", index=False)
    summary = rows.groupby(["dataset", "horizon", "method"], as_index=False).agg(
        seeds=("seed", "nunique"),
        mse_mean=("mse", "mean"),
        mse_std=("mse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        parameters=("parameters", "mean"),
        train_seconds=("train_seconds", "mean"),
    )
    baseline = summary[summary.method == "SparseTSF"][
        ["dataset", "horizon", "mse_mean"]
    ].rename(columns={"mse_mean": "baseline_mse"})
    summary = summary.merge(baseline, on=["dataset", "horizon"], how="left")
    summary["mse_gain_pct"] = 100 * (1 - summary.mse_mean / summary.baseline_mse)
    summary.to_csv(root / "summary.csv", index=False)


def run(dataset, horizon, seed, method, pilot=False, output_root=ROOT):
    root = output_root / ("pilot" if pilot else "formal")
    folder = root / dataset / f"h{horizon}_s{seed}_{method}"
    result = folder / "result.json"
    if result.exists():
        print("SKIP", folder, flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    name = (
        f"{dataset}_formal_{horizon}"
        if dataset == "etth1"
        else f"electricity_sparsetsf_{horizon}"
    )
    config = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    if pilot:
        config.update(epochs=5, patience=3)
    config.update(seed=seed, method=method, pilot=pilot)
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config["device"] = str(device)
    train, val, test = [
        ETTWindowDataset(
            Path(config["data_path"]),
            split,
            config["seq_len"],
            horizon,
            config["dataset"],
        )
        for split in ("train", "val", "test")
    ]
    train_subset = Subset(train, range(0, len(train), 4)) if pilot else train
    config.update(
        train_windows=len(train_subset), val_windows=len(val), test_windows=len(test)
    )
    args = (config["seq_len"], horizon, config["channels"], config["period_len"])
    if method == "SparseTSF" and not pilot:
        old = Path("results/raw/baseline_checkpoints") / dataset / f"h{horizon}_s{seed}"
        if (old / "best.pt").is_file() and (old / "backbone.json").is_file():
            previous = json.loads((old / "backbone.json").read_text(encoding="utf-8"))
            config["checkpoint_source"] = (old / "best.pt").as_posix()
            save_json(folder / "config.json", config)
            save_json(
                result,
                {
                    "dataset": dataset,
                    "horizon": horizon,
                    "seed": seed,
                    "method": method,
                    **previous,
                },
            )
            summarize(root)
            return
    model = build_model(method.lower(), *args)
    save_json(folder / "config.json", config)
    print("START", dataset, horizon, seed, method, flush=True)
    outcome = fit_and_evaluate(
        model,
        train_subset,
        test,
        val,
        config["batch_size"],
        config["epochs"],
        config["learning_rate"],
        device,
        str(folder / "epochs.csv"),
        config["patience"],
        folder / "best.pt",
    )
    save_json(
        result,
        {
            "dataset": dataset,
            "horizon": horizon,
            "seed": seed,
            "method": method,
            **outcome.__dict__,
        },
    )
    summarize(root)
    print("DONE", dataset, horizon, seed, method, outcome, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--dataset", choices=("etth1", "electricity", "both"), default="both"
    )
    parser.add_argument("--horizons", nargs="+", type=int, choices=(96, 192, 336, 720))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    datasets = ("etth1", "electricity") if args.dataset == "both" else (args.dataset,)
    horizons = args.horizons or ([96] if args.pilot else [96, 192, 336, 720])
    seeds = args.seeds or ([42] if args.pilot else [42, 3407, 2026])
    for dataset in datasets:
        for horizon in horizons:
            for seed in seeds:
                for method in args.methods:
                    run(dataset, horizon, seed, method, args.pilot, args.output_root)


if __name__ == "__main__":
    main()
