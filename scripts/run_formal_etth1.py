"""Run the official ETTh1 protocol for all models, horizons and seeds."""

import argparse
from pathlib import Path

import yaml

from sparsetsf.cli import run_etth1


def main() -> None:
    """Execute the formal ETTh1 matrix and preserve every run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/raw/etth1_formal.csv"),
        help="CSV file for the experiment results",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow replacement of an existing output file",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=Path("results/raw/logs"),
        help="directory for per-run training logs",
    )
    args = parser.parse_args()
    base = yaml.safe_load(Path("configs/etth1_formal.yaml").read_text(encoding="utf-8"))
    output = args.output
    if output.exists() and not args.force:
        raise FileExistsError(
            f"Output already exists: {output}. Use --force to replace it."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    args.log_root.mkdir(parents=True, exist_ok=True)
    horizons = [96, 192, 336, 720]
    seeds = [42, 3407, 2026]
    models = ["sparsetsf", "linear", "dlinear"]
    for horizon in horizons:
        config = dict(base)
        config["pred_len"] = horizon
        config_path = Path(f"configs/etth1_formal_{horizon}.yaml")
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        for seed in seeds:
            for model in models:
                log_path = args.log_root / (f"etth1_h{horizon}_{model}_s{seed}.csv")
                run_etth1(config_path, model, seed, output, log_path)
    print(f"completed {len(horizons) * len(seeds) * len(models)} runs")


if __name__ == "__main__":
    main()
