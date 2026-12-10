from __future__ import annotations
import hashlib
import json

from pathlib import Path
from typing import Any
import pandas as pd

from data.loader import DatasetLoader
from evaluation.inspector import DatasetInspector
from agent.client import OllamaResearchClient
from evaluation.data import validate_dataset
from evaluation.engine import run_baseline
from experiments.tracker import ExperimentTracker


class EvoMLWorkflow:
    """
    Coordinates dataset analysis, AI proposal generation,
    experiment execution, and persistent experiment tracking.
    """

    def __init__(
        self,
        research_client: OllamaResearchClient | None = None,
        experiment_tracker: ExperimentTracker | None = None,
    ):
        self.loader = DatasetLoader()
        self.inspector = DatasetInspector()

        self.research_client = (
            research_client
            if research_client is not None
            else OllamaResearchClient()
        )

        self.experiment_tracker = (
            experiment_tracker
            if experiment_tracker is not None
            else ExperimentTracker()
        )

    def prepare_dataframe(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        """Inspect an already-loaded dataset."""

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Dataset must be a pandas DataFrame.")

        if dataframe.empty or len(dataframe.columns) < 2:
            raise ValueError(
                "The dataset must contain at least one feature "
                "column and one target column."
            )

        profile = self.inspector.inspect(dataframe)

        return {
            "dataframe": dataframe,
            "profile": profile,
        }

    def prepare_dataset(
        self,
        file_path: str | Path,
    ) -> dict[str, Any]:
        """Load a CSV dataset and generate its inspection profile."""

        dataframe = self.loader.load_csv(file_path)

        return self.prepare_dataframe(dataframe)

    @staticmethod
    def dataset_fingerprint(dataframe: pd.DataFrame) -> str:
        """Create a stable identifier for a dataset's schema and contents."""

        schema = json.dumps(
            {
                "columns": [str(column) for column in dataframe.columns],
                "dtypes": [str(dtype) for dtype in dataframe.dtypes],
            },
            sort_keys=True,
        )

        row_hashes = pd.util.hash_pandas_object(
            dataframe,
            index=False,
        ).values.tobytes()

        return hashlib.sha256(
            schema.encode("utf-8") + row_hashes
        ).hexdigest()

    def build_dataset_summary(
        self,
        dataframe: pd.DataFrame,
        profile: dict[str, Any],
    ) -> str:
        """Build a compact structured summary for the research agent."""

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

    def _validate_proposal(
        self,
        dataframe: pd.DataFrame,
        proposal: Any,
    ) -> None:
        """Validate the agent's proposed target and task."""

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
                    "The agent selected regression, but the target "
                    "column does not contain numeric values."
                )

    def generate_proposal_from_dataframe(
        self,
        dataframe: pd.DataFrame,
        previous_experiments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Inspect a DataFrame and ask the AI research agent
        to generate a validated experiment proposal.
        """

        dataset_result = self.prepare_dataframe(dataframe)

        profile = dataset_result["profile"]

        dataset_summary = self.build_dataset_summary(
            dataframe,
            profile,
        )

        fingerprint = self.dataset_fingerprint(dataframe)

        if previous_experiments is None:
            saved_history = self.experiment_tracker.load_history(
                limit=50,
            )

            previous_experiments = [
                record
                for record in saved_history
                if record.get("dataset_fingerprint") == fingerprint
            ][-10:]

        proposal = self.research_client.generate_proposal(
            dataset_summary=dataset_summary,
            previous_experiments=previous_experiments,
        )

        self._validate_proposal(dataframe, proposal)

        return {
            "dataframe": dataframe,
            "profile": profile,
            "dataset_summary": dataset_summary,
            "dataset_fingerprint": fingerprint,
            "previous_experiments": previous_experiments,
            "proposal": proposal,
        }

    def generate_proposal(
        self,
        file_path: str | Path,
        previous_experiments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Load a CSV and generate an AI experiment proposal."""

        dataframe = self.loader.load_csv(file_path)

        return self.generate_proposal_from_dataframe(
            dataframe=dataframe,
            previous_experiments=previous_experiments,
        )

    def run_proposal(
        self,
        dataframe: pd.DataFrame,
        proposal_result: dict[str, Any],
        dataset_name: str = "dataset.csv",
    ) -> dict[str, Any]:
        """
        Execute an already-generated proposal after user approval.
        Save the measured result and AI reasoning to SQLite.
        """

        fingerprint = self.dataset_fingerprint(dataframe)

        if proposal_result.get("dataset_fingerprint") != fingerprint:
            raise ValueError(
                "The dataset has changed since the AI proposal "
                "was generated. Generate a new proposal first."
            )

        proposal = proposal_result["proposal"]

        self._validate_proposal(dataframe, proposal)

        experiment_result = run_baseline(
            df=dataframe,
            target=proposal.assessment.target,
            task_type=proposal.assessment.task_type,
            configuration=proposal.configuration,
        )

        experiment_record = {
            key: value
            for key, value in experiment_result.items()
            if key != "pipeline"
        }

        experiment_record.update(
            {
                "dataset_name": dataset_name,
                "dataset_fingerprint": fingerprint,
                "experiment_source": "ai_agent",
                "configuration": proposal.configuration.model_dump(
                    mode="json"
                ),
                "experiment_goal": proposal.experiment_goal,
                "rationale": proposal.rationale,
                "expected_tradeoffs": proposal.expected_tradeoffs,
                "next_steps": proposal.next_steps,
            }
        )

        experiment_id = self.experiment_tracker.save_experiment(
            experiment_record
        )

        return {
            **proposal_result,
            "experiment": experiment_result,
            "experiment_id": experiment_id,
        }

    def run_experiment_from_dataframe(
        self,
        dataframe: pd.DataFrame,
        dataset_name: str = "dataset.csv",
        previous_experiments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Generate and execute an AI proposal for a DataFrame."""

        proposal_result = self.generate_proposal_from_dataframe(
            dataframe=dataframe,
            previous_experiments=previous_experiments,
        )

        return self.run_proposal(
            dataframe=dataframe,
            proposal_result=proposal_result,
            dataset_name=dataset_name,
        )

    def run_experiment(
        self,
        file_path: str | Path,
        previous_experiments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Generate and execute an AI proposal from a CSV file."""

        proposal_result = self.generate_proposal(
            file_path=file_path,
            previous_experiments=previous_experiments,
        )

        return self.run_proposal(
            dataframe=proposal_result["dataframe"],
            proposal_result=proposal_result,
            dataset_name=Path(file_path).name,
        )
