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



def test_run_experiment_persists_result_and_reuses_history(tmp_path,monkeypatch,):
    import pandas as pd

    from agent.schemas import (
        AgentProposal,
        DatasetAssessment,
        PipelineConfig,
    )
    from agent.workflow import EvoMLWorkflow
    from experiments.tracker import ExperimentTracker

    dataframe = pd.DataFrame(
        {
            "feature_a": list(range(20)),
            "feature_b": [value % 3 for value in range(20)],
            "species": ["setosa", "versicolor"] * 10,
        }
    )

    csv_path = tmp_path / "sample.csv"
    dataframe.to_csv(csv_path, index=False)

    proposal = AgentProposal(
        assessment=DatasetAssessment(
            task_type="classification",
            target="species",
            reasoning="The target contains categorical class labels.",
            concerns=[],
        ),
        configuration=PipelineConfig(
            estimator="random_forest",
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=1,
            learning_rate=0.1,
            max_iter=100,
            random_state=42,
        ),
        experiment_goal="Establish a classification performance baseline.",
        rationale=(
            "Random Forest provides a robust starting point "
            "for this classification dataset."
        ),
        expected_tradeoffs=[
            "Larger forests may increase training time."
        ],
        next_steps=[
            "Compare performance with Extra Trees."
        ],
    )

    class FakeResearchClient:
        def __init__(self):
            self.previous_histories = []

        def generate_proposal(
            self,
            dataset_summary,
            previous_experiments=None,
        ):
            self.previous_histories.append(previous_experiments)
            return proposal

    def fake_run_baseline(
        df,
        target,
        task_type,
        configuration,
    ):
        return {
            "created_at": "2026-12-08T12:00:00+00:00",
            "task_type": task_type,
            "target": target,
            "rows": len(df),
            "features": len(df.columns) - 1,
            "train_rows": 16,
            "validation_rows": 4,
            "random_state": configuration.random_state,
            "model": "RandomForestClassifier",
            "metrics": {
                "accuracy": 0.90,
                "f1_weighted": 0.90,
            },
            "runtime_seconds": 0.5,
            "pipeline": object(),
        }

    monkeypatch.setattr(
        "agent.workflow.run_baseline",
        fake_run_baseline,
    )

    research_client = FakeResearchClient()

    tracker = ExperimentTracker(
        tmp_path / "workflow_experiments.db"
    )

    workflow = EvoMLWorkflow(
        research_client=research_client,
        experiment_tracker=tracker,
    )

    result = workflow.run_experiment(csv_path)

    assert result["experiment_id"] == 1
    assert result["experiment"]["metrics"]["accuracy"] == 0.90

    history = tracker.load_history()

    assert len(history) == 1
    assert history[0]["dataset_name"] == "sample.csv"
    assert history[0]["metrics"]["accuracy"] == 0.90
    assert history[0]["configuration"]["estimator"] == "random_forest"
    assert history[0]["experiment_goal"] == proposal.experiment_goal
    assert "pipeline" not in history[0]

    # Generate another proposal and verify that the saved result
    # is supplied to the research agent as previous experiment history.
    workflow.generate_proposal(csv_path)

    previous_history = research_client.previous_histories[-1]

    assert len(previous_history) == 1
    assert previous_history[0]["metrics"]["accuracy"] == 0.90
    assert previous_history[0]["dataset_name"] == "sample.csv"



def test_dataframe_proposal_can_be_approved_saved_and_reused(tmp_path,monkeypatch,):
    import pytest

    from experiments.tracker import ExperimentTracker

    dataframe = pd.DataFrame(
        {
            "age": list(range(40)),
            "group": ["A", "B"] * 20,
            "species": ["setosa", "versicolor"] * 20,
        }
    )

    proposal = AgentProposal(
        assessment=DatasetAssessment(
            task_type="classification",
            target="species",
            reasoning=(
                "The target contains distinct categorical "
                "classes, making classification appropriate."
            ),
            concerns=[],
        ),
        configuration=PipelineConfig(
            estimator="random_forest",
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=2,
            learning_rate=0.1,
            max_iter=100,
            random_state=42,
        ),
        experiment_goal="Evaluate a classification model.",
        rationale=(
            "Random Forest provides a useful starting point "
            "for evaluating this dataset."
        ),
        expected_tradeoffs=[
            "A larger forest can increase training time."
        ],
        next_steps=[
            "Compare the result with Extra Trees."
        ],
    )

    research_client = Mock()
    research_client.generate_proposal.return_value = proposal

    tracker = ExperimentTracker(
        tmp_path / "workflow_experiments.db"
    )

    workflow = EvoMLWorkflow(
        research_client=research_client,
        experiment_tracker=tracker,
    )

    def fake_run_baseline(
        df,
        target,
        task_type,
        configuration,
    ):
        return {
            "created_at": "2026-12-09T12:00:00+00:00",
            "task_type": task_type,
            "target": target,
            "rows": len(df),
            "features": len(df.columns) - 1,
            "train_rows": 32,
            "validation_rows": 8,
            "random_state": configuration.random_state,
            "model": "RandomForestClassifier",
            "metrics": {
                "accuracy": 0.90,
                "f1_weighted": 0.90,
            },
            "runtime_seconds": 0.5,
            "pipeline": object(),
        }

    monkeypatch.setattr(
        "agent.workflow.run_baseline",
        fake_run_baseline,
    )

    # Generate the AI proposal without executing the model.
    proposal_result = workflow.generate_proposal_from_dataframe(
        dataframe
    )

    assert proposal_result["proposal"] is proposal
    assert proposal_result["previous_experiments"] == []

    # A proposal must not be executed against a changed dataset.
    changed_dataframe = dataframe.copy()
    changed_dataframe.loc[0, "age"] = 999

    with pytest.raises(ValueError, match="dataset has changed"):
        workflow.run_proposal(
            dataframe=changed_dataframe,
            proposal_result=proposal_result,
            dataset_name="sample.csv",
        )

    # Approve and execute the original proposal.
    result = workflow.run_proposal(
        dataframe=dataframe,
        proposal_result=proposal_result,
        dataset_name="sample.csv",
    )

    assert result["experiment_id"] == 1
    assert result["experiment"]["metrics"]["accuracy"] == 0.90

    saved_history = tracker.load_history()

    assert len(saved_history) == 1
    assert saved_history[0]["experiment_source"] == "ai_agent"
    assert saved_history[0]["dataset_name"] == "sample.csv"
    assert saved_history[0]["metrics"]["accuracy"] == 0.90
    assert saved_history[0]["configuration"]["estimator"] == "random_forest"
    assert "pipeline" not in saved_history[0]

    # Generate another proposal and verify that the previous
    # measured result is passed into the research agent.
    workflow.generate_proposal_from_dataframe(dataframe)

    previous_history = (
        research_client.generate_proposal.call_args.kwargs[
            "previous_experiments"
        ]
    )

    assert len(previous_history) == 1
    assert previous_history[0]["metrics"]["accuracy"] == 0.90
    assert previous_history[0]["dataset_fingerprint"] == (
        proposal_result["dataset_fingerprint"]
    )

