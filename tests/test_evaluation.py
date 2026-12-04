import pandas as pd
import pytest

from evaluation.engine import run_baseline
from evaluation.data import validate_dataset


def sample_df():
    return pd.DataFrame({
        "x": list(range(30)),
        "category": ["a", "b", "c"] * 10,
        "label": ["low", "mid", "high"] * 10,
    })


def test_classification_baseline_returns_metrics_and_pipeline():
    result = run_baseline(sample_df(), "label", "classification")
    assert "accuracy" in result["metrics"]
    assert "f1_weighted" in result["metrics"]
    assert result["train_rows"] + result["validation_rows"] == 30
    assert result["pipeline"] is not None


def test_invalid_target_raises():
    with pytest.raises(ValueError, match="not found"):
        validate_dataset(sample_df(), "missing")


def test_regression_baseline():
    df = pd.DataFrame({"x": range(40), "y": [float(i * 2) for i in range(40)]})
    result = run_baseline(df, "y", "regression")
    assert "rmse" in result["metrics"]
    assert "mae" in result["metrics"]
