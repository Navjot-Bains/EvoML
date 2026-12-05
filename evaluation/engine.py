from __future__ import annotations
from datetime import datetime, timezone
from typing import Any
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from agent.schemas import PipelineConfig
from evaluation.data import split_features_target, validate_dataset
from evaluation.metrics import calculate_metrics



def _build_pipeline(
    X: pd.DataFrame,
    task_type: str,
    random_state: int,
    configuration: PipelineConfig | None = None,
) -> Pipeline:
    numeric_columns = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = [
        column for column in X.columns
        if column not in numeric_columns
    ]

    # HistGradientBoosting requires dense input.
    use_dense_encoding = (
        configuration is not None
        and configuration.estimator == "hist_gradient_boosting"
    )

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not use_dense_encoding,
                ),
            ),
        ]
    )

    transformers = []

    if numeric_columns:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    estimator_name = (
        configuration.estimator
        if configuration is not None
        else "random_forest"
    )

    if task_type == "classification":
        if estimator_name == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=configuration.n_estimators if configuration else 200,
                max_depth=configuration.max_depth if configuration else None,
                min_samples_leaf=configuration.min_samples_leaf if configuration else 1,
                random_state=configuration.random_state if configuration else random_state,
                n_jobs=-1,
                class_weight="balanced_subsample",
            )

        elif estimator_name == "extra_trees":
            estimator = ExtraTreesClassifier(
                n_estimators=configuration.n_estimators,
                max_depth=configuration.max_depth,
                min_samples_leaf=configuration.min_samples_leaf,
                random_state=configuration.random_state,
                n_jobs=-1,
                class_weight="balanced",
            )

        elif estimator_name == "hist_gradient_boosting":
            estimator = HistGradientBoostingClassifier(
                learning_rate=configuration.learning_rate,
                max_iter=configuration.max_iter,
                max_depth=configuration.max_depth,
                min_samples_leaf=configuration.min_samples_leaf,
                random_state=configuration.random_state,
            )

        else:
            raise ValueError(f"Unsupported estimator: {estimator_name}")

    elif task_type == "regression":
        if estimator_name == "random_forest":
            estimator = RandomForestRegressor(
                n_estimators=configuration.n_estimators if configuration else 200,
                max_depth=configuration.max_depth if configuration else None,
                min_samples_leaf=configuration.min_samples_leaf if configuration else 1,
                random_state=configuration.random_state if configuration else random_state,
                n_jobs=-1,
            )

        elif estimator_name == "extra_trees":
            estimator = ExtraTreesRegressor(
                n_estimators=configuration.n_estimators,
                max_depth=configuration.max_depth,
                min_samples_leaf=configuration.min_samples_leaf,
                random_state=configuration.random_state,
                n_jobs=-1,
            )

        elif estimator_name == "hist_gradient_boosting":
            estimator = HistGradientBoostingRegressor(
                learning_rate=configuration.learning_rate,
                max_iter=configuration.max_iter,
                max_depth=configuration.max_depth,
                min_samples_leaf=configuration.min_samples_leaf,
                random_state=configuration.random_state,
            )

        else:
            raise ValueError(f"Unsupported estimator: {estimator_name}")

    else:
        raise ValueError(
            "task_type must be 'classification' or 'regression'."
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def run_baseline(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    validation_size: float = 0.2,
    random_state: int = 42,
    configuration: PipelineConfig | None = None,
) -> dict[str, Any]:
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be 'classification' or 'regression'.")

    if configuration is not None:
        random_state = configuration.random_state

    validate_dataset(df, target)
    X, y = split_features_target(df, target)
    
    if task_type == "regression":
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError("Regression targets must contain numeric values.")
        
    stratify = None
    if task_type == "classification":
        counts = y.value_counts()
        # Stratify only when every class has enough members for both partitions.
        if counts.min() >= 2 and counts.size > 1:
            stratify = y

    try:
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=validation_size, random_state=random_state,
            stratify=stratify
        )
    except ValueError as exc:
        raise ValueError(
            "Could not create the requested split. Add more rows per class or adjust the validation size."
        ) from exc

    pipeline = _build_pipeline(X_train, task_type, random_state, configuration,)
    started = time.perf_counter()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_valid)
    elapsed = time.perf_counter() - started

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task_type": task_type,
        "target": target,
        "rows": int(len(df)),
        "features": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_valid)),
        "random_state": int(random_state),
        "model": type(pipeline.named_steps["model"]).__name__,        
        "metrics": calculate_metrics(task_type, y_valid, predictions),
        "runtime_seconds": round(elapsed, 4),
        "pipeline": pipeline,
    }
