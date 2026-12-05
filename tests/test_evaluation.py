import pandas as pd
import pytest

from evaluation.engine import run_baseline
from evaluation.data import validate_dataset
from agent.schemas import PipelineConfig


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


def test_invalid_task_type_raises():
    with pytest.raises(ValueError, match="task_type"):
        run_baseline(sample_df(), "label", "clustering")


def test_regression_rejects_non_numeric_target():
    with pytest.raises(ValueError, match="numeric"):
        run_baseline(sample_df(), "label", "regression")


def test_invalid_validation_size_raises():
    with pytest.raises(ValueError, match="validation"):
        run_baseline(
            sample_df(),
            "label",
            "classification",
            validation_size=1.5,
        )

@pytest.mark.parametrize(
    ("estimator", "expected_model"),
    [
        ("random_forest", "RandomForestClassifier"),
        ("extra_trees", "ExtraTreesClassifier"),
        ("hist_gradient_boosting", "HistGradientBoostingClassifier"),
    ],
)
def test_classification_estimators(estimator, expected_model):
    configuration = PipelineConfig(
        estimator=estimator,
        n_estimators=50,
        max_depth=5,
        min_samples_leaf=2,
        learning_rate=0.1,
        max_iter=50,
        random_state=42,
    )

    result = run_baseline(
        sample_df(),
        "label",
        "classification",
        configuration=configuration,
    )

    assert result["model"] == expected_model
    assert "accuracy" in result["metrics"]
    assert "f1_weighted" in result["metrics"]
    assert result["pipeline"] is not None



@pytest.mark.parametrize(
    ("estimator", "expected_model"),
    [
        ("random_forest", "RandomForestRegressor"),
        ("extra_trees", "ExtraTreesRegressor"),
        ("hist_gradient_boosting", "HistGradientBoostingRegressor"),
    ],
)
def test_regression_estimators(estimator, expected_model):
    df = pd.DataFrame({
        "x": list(range(40)),
        "category": ["a", "b", "c", "d"] * 10,
        "target": [float(i * 2) for i in range(40)],
    })

    configuration = PipelineConfig(estimator=estimator, n_estimators=50, max_depth=5, min_samples_leaf=2, learning_rate=0.1, max_iter=50, random_state=42,)

    result = run_baseline(df, "target", "regression", configuration=configuration, )

    assert result["model"] == expected_model
    assert "rmse" in result["metrics"]
    assert "mae" in result["metrics"]
    assert result["pipeline"] is not None
