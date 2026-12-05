import pandas as pd
import pytest
from evaluation.inspector import DatasetInspector

def test_inspect_basic_dataset():
    dataframe = pd.DataFrame({
        "age": [22, 25, 30, 35],
        "salary": [40000, 50000, 60000, 70000],
        "department": ["IT", "HR", "IT", "Finance"],
    })

    profile = DatasetInspector().inspect(dataframe)

    assert profile["row_count"] == 4
    assert profile["column_count"] == 3
    assert profile["numeric_columns"] == ["age", "salary"]
    assert profile["categorical_columns"] == ["department"]
    assert profile["missing_cells"] == 0
    assert profile["duplicate_rows"] == 0

def test_detect_missing_values():
    dataframe = pd.DataFrame({
        "age": [22, None, 30, 35],
        "salary": [40000, 50000, None, 70000],
    })

    profile = DatasetInspector().inspect(dataframe)

    assert profile["missing_cells"] == 2
    assert profile["missing_percentage"] == 25.0
    assert profile["column_profiles"]["age"]["missing_values"] == 1
    assert profile["column_profiles"]["salary"]["missing_values"] == 1


def test_detect_duplicate_rows():
    dataframe = pd.DataFrame({
        "age": [22, 25, 22],
        "department": ["IT", "HR", "IT"],
    })

    profile = DatasetInspector().inspect(dataframe)

    assert profile["duplicate_rows"] == 1
    assert any("duplicate rows" in concern for concern in profile["concerns"])


def test_detect_constant_columns():
    dataframe = pd.DataFrame({
        "age": [22, 25, 30],
        "country": ["Canada", "Canada", "Canada"],
    })

    profile = DatasetInspector().inspect(dataframe)
    assert profile["constant_columns"] == ["country"]
    assert profile["column_profiles"]["country"]["is_constant"] is True


def test_detect_high_missing_columns():
    dataframe = pd.DataFrame({
        "age": [22, 25, 30, 35],
        "income": [None, None, None, 50000],
    })

    profile = DatasetInspector().inspect(dataframe)
    assert profile["high_missing_columns"] == ["income"]


def test_reject_empty_dataframe():
    dataframe = pd.DataFrame()

    with pytest.raises(ValueError, match="empty dataset"):
        DatasetInspector().inspect(dataframe)


def test_reject_non_dataframe_input():
    with pytest.raises(TypeError, match="Pandas DataFrame"):
        DatasetInspector().inspect([1, 2, 3])
