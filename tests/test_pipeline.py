from pathlib import Path

from src.multi_agent_ds import run


def test_end_to_end(tmp_path: Path):
    report = run(tmp_path)
    metrics = report["validation"]["holdout_metrics"]
    assert "baseline_majority" in metrics
    assert "logistic_regression" in metrics
    assert report["validation"]["holdout_rows"] > 0
    assert (tmp_path / "holdout_predictions.csv").exists()
