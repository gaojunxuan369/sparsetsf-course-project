"""Run the repository smoke test from the project root."""

from pathlib import Path

from sparsetsf.cli import run_smoke


def main() -> None:
    """Execute the configured synthetic smoke experiment."""
    metrics = run_smoke(Path("configs/smoke.yaml"))
    print(metrics)


if __name__ == "__main__":
    main()
