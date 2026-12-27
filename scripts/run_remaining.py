"""Run pending matrix cells, retaining separate logs and resolved configurations."""

import argparse
import csv
from pathlib import Path

import yaml

from sparsetsf.cli import run_etth1


def main() -> None:
    """Run a selected dataset and model, resuming completed seed rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["etth1", "electricity"], required=True)
    parser.add_argument(
        "--model", choices=["sparsetsf", "linear", "dlinear", "patchtst"], required=True
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw"),
        help="directory for result CSV files and logs",
    )
    args = parser.parse_args()
    base = yaml.safe_load(
        Path(f"configs/{args.dataset}_formal.yaml").read_text(encoding="utf-8")
    )
    if args.model == "patchtst":
        base["learning_rate"] = 0.0001
        base["batch_size"] = 8 if args.dataset == "etth1" else 1
    if args.batch_size:
        base["batch_size"] = args.batch_size
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "logs").mkdir(parents=True, exist_ok=True)
    output = output_root / f"{args.dataset}_{args.model}_formal.csv"
    completed = set()
    if output.exists():
        with output.open(encoding="utf-8") as handle:
            completed = {
                (int(row["pred_len"]), int(row["seed"]))
                for row in csv.DictReader(handle)
            }
    for horizon in (96, 192, 336, 720):
        config = {**base, "pred_len": horizon}
        path = Path(f"configs/{args.dataset}_{args.model}_{horizon}.yaml")
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        for seed in (42, 3407, 2026):
            if (horizon, seed) in completed:
                continue
            log = (
                output_root
                / "logs"
                / (f"{args.dataset}_h{horizon}_{args.model}_s{seed}.csv")
            )
            run_etth1(path, args.model, seed, output, log)


if __name__ == "__main__":
    main()
