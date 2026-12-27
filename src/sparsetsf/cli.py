"""Command-line entry points for reproducibility checks."""

import argparse
import csv
from pathlib import Path

import torch
import yaml

from sparsetsf.baselines import build_model
from sparsetsf.config import ExperimentConfig
from sparsetsf.data import ETTWindowDataset, batches, synthetic_windows
from sparsetsf.metrics import mae, mse
from sparsetsf.models import SparseTSF
from sparsetsf.seed import seed_everything
from sparsetsf.trainer import fit_and_evaluate


def run_smoke(config_path: Path) -> dict[str, float]:
    """Run one deterministic synthetic training pass and return metrics."""
    config = ExperimentConfig.from_yaml(config_path)
    seed_everything(config.seed)
    use_cuda = config.device == "cuda" or (
        config.device == "auto" and torch.cuda.is_available()
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    inputs, targets = synthetic_windows(
        16, config.seq_len, config.pred_len, config.channels, config.seed
    )
    model = SparseTSF(
        config.seq_len,
        config.pred_len,
        config.channels,
        config.period_len,
        config.model_type,
        config.hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    model.train()
    for _ in range(config.epochs):
        for batch_inputs, batch_targets in batches(inputs, targets, config.batch_size):
            predictions = model(batch_inputs.to(device))
            loss = torch.mean((predictions - batch_targets.to(device)) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = model(inputs.to(device)).cpu()
    return {"mse": mse(predictions, targets), "mae": mae(predictions, targets)}


def run_etth1(
    config_path: Path,
    model_name: str,
    seed: int,
    output_path: Path,
    log_path: Path | None = None,
) -> None:
    """Run one ETTh1 train/test experiment and append a CSV result row."""
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    seed_everything(seed)
    device = torch.device(
        "cuda"
        if config.get("device", "auto") == "cuda"
        or (config.get("device", "auto") == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    dataset = config.get("dataset", "ETTh1")
    train_set = ETTWindowDataset(
        Path(config["data_path"]),
        "train",
        config["seq_len"],
        config["pred_len"],
        dataset,
    )
    val_set = ETTWindowDataset(
        Path(config["data_path"]), "val", config["seq_len"], config["pred_len"], dataset
    )
    test_set = ETTWindowDataset(
        Path(config["data_path"]),
        "test",
        config["seq_len"],
        config["pred_len"],
        dataset,
    )
    model = build_model(
        model_name,
        config["seq_len"],
        config["pred_len"],
        config["channels"],
        config["period_len"],
    )
    result = fit_and_evaluate(
        model,
        train_set,
        test_set,
        val_set,
        config["batch_size"],
        config["epochs"],
        config["learning_rate"],
        device,
        str(log_path) if log_path else None,
        config.get("patience", 5),
        lr_decay=config.get("lr_decay", 0.8),
        lr_warmup_epochs=config.get("lr_warmup_epochs", 3),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "model": model_name,
        "seed": seed,
        "seq_len": config["seq_len"],
        "pred_len": config["pred_len"],
        "period_len": config["period_len"],
        "device": str(device),
        **result.__dict__,
    }
    has_header = output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not has_header:
            writer.writeheader()
        writer.writerow(row)
    print(row)


def main() -> None:
    """Parse CLI arguments and execute a requested command."""
    parser = argparse.ArgumentParser(description="SparseTSF reproduction tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke", help="run a synthetic smoke experiment")
    smoke.add_argument("--config", type=Path, required=True)
    train = subparsers.add_parser("train", help="run one ETTh1 experiment")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument(
        "--model",
        choices=[
            "sparsetsf",
            "adaptive_state",
            "adaptive_scaled",
            "adaptive_horizon",
            "adaptive_centered",
            "linear",
            "dlinear",
            "patchtst",
        ],
        required=True,
    )
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--output", type=Path, default=Path("results/raw/etth1.csv"))
    train.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "smoke":
        metrics = run_smoke(args.config)
        print(f"smoke metrics: mse={metrics['mse']:.6f}, mae={metrics['mae']:.6f}")
    elif args.command == "train":
        run_etth1(args.config, args.model, args.seed, args.output, args.log)


if __name__ == "__main__":
    main()
