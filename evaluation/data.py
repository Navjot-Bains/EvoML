from __future__ import annotations

import pandas as pd


def validate_dataset(df: pd.DataFrame, target: str) -> None:
    if df.empty:
        raise ValueError("The uploaded dataset is empty.")
    if len(df.columns) < 2:
        raise ValueError("The dataset must contain at least one feature and one target.")
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} was not found.")
    if df[target].isna().all():
        raise ValueError("The target column contains only missing values.")
    if df[target].nunique(dropna=True) < 2:
        raise ValueError("The target must contain at least two distinct values.")
    if len(df) < 10:
        raise ValueError("Please provide at least 10 rows for a meaningful train/validation split.")


def split_features_target(df: pd.DataFrame, target: str):
    clean = df.dropna(subset=[target]).copy()
    X = clean.drop(columns=[target])
    y = clean[target]
    if X.shape[1] == 0:
        raise ValueError("No feature columns remain after selecting the target.")
    # Drop columns that are entirely missing; imputers cannot infer their values.
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("All feature columns are empty.")
    return X, y
