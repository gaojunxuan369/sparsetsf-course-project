from pathlib import Path

from sparsetsf.cli import run_smoke


def test_smoke_experiment_is_finite() -> None:
    metrics = run_smoke(Path("configs/smoke.yaml"))
    assert set(metrics) == {"mse", "mae"}
    assert all(value >= 0 for value in metrics.values())
