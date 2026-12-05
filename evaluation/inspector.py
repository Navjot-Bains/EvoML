from typing import Any
import pandas as pd

class DatasetInspector:
    """
    Inspects a Pandas DataFrame and produces a structured
    profile containing its dimensions, column information,
    missing values, duplicates, and data quality concerns.
    """

    def inspect(self, dataframe: pd.DataFrame) -> dict[str, Any]:
        """
        Analyze a DataFrame and return a dataset profile.

        Args:
            dataframe: The dataset to inspect.

        Returns:
            A dictionary containing dataset characteristics.

        Raises:
            TypeError: If the input is not a Pandas DataFrame.
            ValueError: If the dataset is empty.
        """

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Cannot inspect an empty dataset.")

        if len(dataframe.columns) == 0:
            raise ValueError("Dataset must contain at least one column.")

        column_profiles = {}

        for column in dataframe.columns:
            series = dataframe[column]

            column_profiles[str(column)] = {
                "data_type": str(series.dtype),
                "missing_values": int(series.isna().sum()),
                "missing_percentage": round(
                    float(series.isna().mean() * 100), 2
                ),
                "unique_values": int(series.nunique()),
                "is_numeric": pd.api.types.is_numeric_dtype(series),
                "is_categorical": (
                    pd.api.types.is_object_dtype(series)
                    or pd.api.types.is_string_dtype(series)
                    or isinstance(series.dtype, pd.CategoricalDtype)
                    or pd.api.types.is_bool_dtype(series)
                ),
                "is_constant": series.nunique(dropna=False) <= 1,
            }

        numeric_columns = [
            column
            for column, profile in column_profiles.items()
            if profile["is_numeric"]
        ]

        categorical_columns = [
            column
            for column, profile in column_profiles.items()
            if profile["is_categorical"]
        ]

        total_cells = dataframe.shape[0] * dataframe.shape[1]
        missing_cells = int(dataframe.isna().sum().sum())

        concerns = []

        if missing_cells > 0:
            concerns.append(
                "Dataset contains missing values that may require handling."
            )

        duplicate_rows = int(dataframe.duplicated().sum())

        if duplicate_rows > 0:
            concerns.append(
                "Dataset contains duplicate rows."
            )

        constant_columns = [
            column
            for column, profile in column_profiles.items()
            if profile["is_constant"]
        ]

        if constant_columns:
            concerns.append(
                "Dataset contains constant columns with no variation."
            )

        high_missing_columns = [
            column
            for column, profile in column_profiles.items()
            if profile["missing_percentage"] >= 50
        ]

        if high_missing_columns:
            concerns.append(
                "Some columns have at least 50% missing values."
            )

        return {
            "row_count": int(dataframe.shape[0]),
            "column_count": int(dataframe.shape[1]),
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "duplicate_rows": duplicate_rows,
            "missing_cells": missing_cells,
            "missing_percentage": round(
                (missing_cells / total_cells) * 100, 2
            ),
            "constant_columns": constant_columns,
            "high_missing_columns": high_missing_columns,
            "column_profiles": column_profiles,
            "concerns": concerns,
        }
