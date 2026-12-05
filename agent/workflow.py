import json
from pathlib import Path
from typing import Any
import pandas as pd
from data.loader import DatasetLoader
from evaluation.inspector import DatasetInspector
from agent.client import OllamaResearchClient
from evaluation.data import validate_dataset
from evaluation.engine import run_baseline

class EvoMLWorkflow:
    """
    Coordinates dataset loading and inspection
    for the EvoML research agent.
    """

    def __init__(self,research_client: OllamaResearchClient | None = None,):
        self.loader = DatasetLoader()
        self.inspector = DatasetInspector()
        self.research_client = (
            research_client
            if research_client is not None
            else OllamaResearchClient()
        )
        
    def prepare_dataset(
        self,
        file_path: str | Path,
    ) -> dict[str, Any]:
        """
        Load a CSV dataset and generate its inspection profile.
        """
        dataframe = self.loader.load_csv(file_path)
        dataset_profile = self.inspector.inspect(dataframe)

        return {
            "dataframe": dataframe,
            "profile": dataset_profile,
        }

    def build_dataset_summary(self,dataframe: pd.DataFrame,profile: dict[str, Any],) -> str:
        """
        Build a compact, structured summary for the research agent.
        """

        column_details = {}

        for column in dataframe.columns:
            column_name = str(column)

            column_details[column_name] = {
                **profile["column_profiles"][column_name],
                "sample_values": (
                    dataframe[column]
                    .dropna()
                    .head(5)
                    .tolist()
                ),
            }

        summary = {
            "dataset_overview": {
                "rows": profile["row_count"],
                "columns": profile["column_count"],
                "numeric_columns": profile["numeric_columns"],
                "categorical_columns": profile["categorical_columns"],
                "missing_cells": profile["missing_cells"],
                "missing_percentage": profile["missing_percentage"],
                "duplicate_rows": profile["duplicate_rows"],
            },
            "column_details": column_details,
            "data_quality_concerns": profile["concerns"],
        }

        return json.dumps(summary, indent=2, default=str)

    def generate_proposal(self,file_path: str | Path, previous_experiments: list[dict[str, Any]] | None = None,) -> dict[str, Any]:
        """
        Load and inspect a dataset, then generate an AI experiment proposal.
        """

        dataset_result = self.prepare_dataset(file_path)

        dataframe = dataset_result["dataframe"]
        profile = dataset_result["profile"]

        dataset_summary = self.build_dataset_summary(
            dataframe,
            profile,
        )

        proposal = self.research_client.generate_proposal(
            dataset_summary=dataset_summary,
            previous_experiments=previous_experiments,
        )
        
        target = proposal.assessment.target
        task_type = proposal.assessment.task_type

        if target not in dataframe.columns:
            raise ValueError(
                f"The agent selected target '{target}', "
                "but that column does not exist in the dataset."
            )

        validate_dataset(dataframe, target)

        if task_type == "regression":
            if not pd.api.types.is_numeric_dtype(dataframe[target]):
                raise ValueError(
                    "The agent selected regression, but the target column "
                    "does not contain numeric values."
                )
        return {
            "dataframe": dataframe,
            "profile": profile,
            "dataset_summary": dataset_summary,
            "proposal": proposal,
        }



    def run_experiment(
        self,
        file_path: str | Path,
        previous_experiments: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:

        """
        Generate an AI proposal and execute its ML configuration.
        """

        proposal_result = self.generate_proposal(
            file_path=file_path,
            previous_experiments=previous_experiments,
        )

        dataframe = proposal_result["dataframe"]
        proposal = proposal_result["proposal"]

        experiment_result = run_baseline(
            df=dataframe,
            target=proposal.assessment.target,
            task_type=proposal.assessment.task_type,
            configuration=proposal.configuration,
        )

        return {
            **proposal_result,
            "experiment": experiment_result,
        }
