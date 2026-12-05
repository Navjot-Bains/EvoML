import pandas as pd
from agent.workflow import EvoMLWorkflow
import json
from unittest.mock import Mock, patch
from agent.schemas import (
    AgentProposal,
    DatasetAssessment,
    PipelineConfig,
)


def test_build_dataset_summary():
    workflow = EvoMLWorkflow(research_client=object())

    dataframe = pd.DataFrame({
        "age": [20, 25, 30],
        "category": ["A", "B", "A"],
        "target": [0, 1, 0],
    })

    profile = workflow.inspector.inspect(dataframe)
    summary = workflow.build_dataset_summary(dataframe, profile)

    assert '"rows": 3' in summary
    assert '"age"' in summary
    assert '"sample_values": [' in summary
    assert '"data_quality_concerns"' in summary


def test_prepare_dataset_loads_and_inspects_csv(tmp_path):
    dataset = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "income": [30000, 40000, 50000, 60000],
        "category": ["A", "B", "A", "B"],
        "target": [0, 1, 0, 1],
    })

    file_path = tmp_path / "sample.csv"
    dataset.to_csv(file_path, index=False)
    workflow = EvoMLWorkflow()
    result = workflow.prepare_dataset(file_path)

    assert isinstance(result["dataframe"], pd.DataFrame)
    assert result["profile"]["row_count"] == 4
    assert result["profile"]["column_count"] == 4
    assert "age" in result["profile"]["numeric_columns"]
    assert "category" in result["profile"]["categorical_columns"]


def test_generate_proposal_uses_dataset_and_research_client(tmp_path):
    dataframe = pd.DataFrame({
        "age": list(range(20)),
        "income": list(range(30000, 50000, 1000)),
        "target": [0, 1] * 10,
    })

    file_path = tmp_path / "dataset.csv"
    dataframe.to_csv(file_path, index=False)

    mock_client = Mock()

    mock_proposal = Mock()
    mock_proposal.assessment.target = "target"

    mock_client.generate_proposal.return_value = mock_proposal

    workflow = EvoMLWorkflow(research_client=mock_client)

    result = workflow.generate_proposal(file_path)

    assert result["profile"]["row_count"] == 20
    assert result["proposal"] is mock_proposal

    mock_client.generate_proposal.assert_called_once()

    call_arguments = mock_client.generate_proposal.call_args.kwargs

    summary = json.loads(call_arguments["dataset_summary"])

    assert summary["dataset_overview"]["rows"] == 20
    assert summary["dataset_overview"]["columns"] == 3



def test_generate_proposal_rejects_missing_target(tmp_path):
    dataframe = pd.DataFrame({
        "age": list(range(20)),
        "target": [0, 1] * 10,
    })

    file_path = tmp_path / "dataset.csv"
    dataframe.to_csv(file_path, index=False)

    mock_client = Mock()
    mock_proposal = Mock()
    mock_proposal.assessment.target = "missing_column"
    mock_proposal.assessment.task_type = "classification"
    mock_client.generate_proposal.return_value = mock_proposal

    workflow = EvoMLWorkflow(research_client=mock_client)

    import pytest

    with pytest.raises(ValueError, match="does not exist"):
        workflow.generate_proposal(file_path)


def test_generate_proposal_rejects_non_numeric_regression_target(tmp_path):
    dataframe = pd.DataFrame({
        "age": list(range(20)),
        "target": ["low", "high"] * 10,
    })

    file_path = tmp_path / "dataset.csv"
    dataframe.to_csv(file_path, index=False)

    mock_client = Mock()
    mock_proposal = Mock()
    mock_proposal.assessment.target = "target"
    mock_proposal.assessment.task_type = "regression"
    mock_client.generate_proposal.return_value = mock_proposal

    workflow = EvoMLWorkflow(research_client=mock_client)

    import pytest
    with pytest.raises(ValueError, match="numeric values"):
        workflow.generate_proposal(file_path)

def test_run_experiment_executes_ai_configuration(tmp_path):
    dataframe = pd.DataFrame({
        "age": list(range(40)),
        "income": list(range(40000, 80000, 1000)),
        "target": ["low", "high"] * 20,
    })

    file_path = tmp_path / "dataset.csv"
    dataframe.to_csv(file_path, index=False)

    proposal = AgentProposal(
        assessment=DatasetAssessment(
            task_type="classification",
            target="target",
            reasoning="The target contains two distinct categories.",
            concerns=[],
        ),
        configuration=PipelineConfig(
            estimator="random_forest",
            n_estimators=50,
            max_depth=5,
            min_samples_leaf=2,
            learning_rate=0.1,
            max_iter=50,
            random_state=42,
        ),
        experiment_goal="Evaluate a classification pipeline.",
        rationale=(
            "Random Forest provides a robust starting point "
            "for this classification problem."
        ),
        expected_tradeoffs=[
            "The model may require more memory."
        ],
        next_steps=[
            "Compare its performance with Extra Trees."
        ],
    )

    mock_client = Mock()
    mock_client.generate_proposal.return_value = proposal

    previous_experiments = [
        {"model": "RandomForestClassifier", "accuracy": 0.75}
    ]

    expected_experiment = {
        "model": "RandomForestClassifier",
        "metrics": {
            "accuracy": 0.90,
            "f1_weighted": 0.89,
        },
    }

    workflow = EvoMLWorkflow(research_client=mock_client)

    with patch(
        "agent.workflow.run_baseline",
        return_value=expected_experiment,
    ) as mock_run_baseline:

        result = workflow.run_experiment(
            file_path=file_path,
            previous_experiments=previous_experiments,
        )

    assert result["proposal"] is proposal
    assert result["experiment"] is expected_experiment

    mock_client.generate_proposal.assert_called_once()

    mock_client_arguments = (
        mock_client.generate_proposal.call_args.kwargs
    )

    assert (
        mock_client_arguments["previous_experiments"]
        == previous_experiments
    )

    mock_run_baseline.assert_called_once_with(
        df=result["dataframe"],
        target="target",
        task_type="classification",
        configuration=proposal.configuration,
    )

