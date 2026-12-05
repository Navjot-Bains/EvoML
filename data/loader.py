from pathlib import Path
import pandas as pd

class DatasetLoader:
    """
    Loads datasets from supported file formats into Pandas DataFrames.
    """

    def load_csv(self, file_path: str | Path) -> pd.DataFrame:
        """
        Load a CSV file and return its contents as a DataFrame.

        Args:
            file_path: Path to the CSV file.

        Returns:
            A Pandas DataFrame containing the dataset.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a CSV or contains no data.
            OSError: If the file cannot be accessed.
            pandas.errors.ParserError: If the CSV cannot be parsed.
        """

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Dataset path must point to a file: {path}"
            )

        if path.suffix.lower() != ".csv":
            raise ValueError(
                "Unsupported file format. Please provide a CSV file."
            )


        try:
            dataframe = pd.read_csv(path)
        except pd.errors.EmptyDataError as error:
            raise ValueError("The CSV file contains no data.") from error
        

        if dataframe.empty:
            raise ValueError(
                "The CSV file contains no data."
            )

        if len(dataframe.columns) == 0:
            raise ValueError(
                "The CSV file does not contain any columns."
            )

        return dataframe
