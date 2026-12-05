import pandas as pd
import pytest
from data.loader import DatasetLoader

def test_load_valid_csv(tmp_path):
    csv_file = tmp_path / "sample.csv"

    csv_file.write_text(
        "age,department\n"
        "25,IT\n"
        "30,HR\n",
        encoding="utf-8",
    )

    dataframe = DatasetLoader().load_csv(csv_file)
    assert isinstance(dataframe, pd.DataFrame)
    assert dataframe.shape == (2, 2)
    assert list(dataframe.columns) == ["age", "department"]


def test_reject_missing_file(tmp_path):
    csv_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="not found"):
        DatasetLoader().load_csv(csv_file)


def test_reject_unsupported_file_format(tmp_path):
    text_file = tmp_path / "sample.txt"
    text_file.write_text("some data", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        DatasetLoader().load_csv(text_file)


def test_reject_empty_csv(tmp_path):
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="no data"):
        DatasetLoader().load_csv(csv_file)


def test_load_existing_project_dataset():
    csv_file = "data/sample_classification.csv"

    dataframe = DatasetLoader().load_csv(csv_file)

    assert not dataframe.empty
    assert len(dataframe.columns) > 0
