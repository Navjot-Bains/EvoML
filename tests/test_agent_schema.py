import pytest
from pydantic import ValidationError
from agent.schemas import AgentProposal, PipelineConfig

def valid_proposal():
    return {
        "assessment": {
            "task_type": "classification",
            "target": "species",
            "reasoning": "The target contains multiple distinct categories.",
            "concerns": [],
        },
        "configuration": {
            "estimator": "random_forest",
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 2,
            "random_state": 42,
        },
        "experiment_goal": "Improve classification performance.",
        "rationale": (
            "A Random Forest provides a useful ensemble baseline "
            "for comparing alternative model configurations."
        ),
        "expected_tradeoffs": ["Higher computational cost."],
        "next_steps": ["Compare validation F1 scores."],
    }

def test_valid_proposal():
    proposal = AgentProposal.model_validate(valid_proposal())

    assert proposal.configuration.estimator == "random_forest"
    assert proposal.configuration.n_estimators == 200

def test_invalid_estimator():
    proposal_data = valid_proposal()
    proposal_data["configuration"]["estimator"] = "unknown_model"

    with pytest.raises(ValidationError):
        AgentProposal.model_validate(proposal_data)

def test_invalid_tree_count():
    proposal_data = valid_proposal()
    proposal_data["configuration"]["n_estimators"] = 5000

    with pytest.raises(ValidationError):
        AgentProposal.model_validate(proposal_data)

def test_random_forest_requires_n_estimators():
    proposal_data = valid_proposal()
    proposal_data["configuration"].pop("n_estimators")

    with pytest.raises(ValidationError, match="requires n_estimators"):
        AgentProposal.model_validate(proposal_data)

def test_extra_trees_uses_tree_parameters():
    configuration = PipelineConfig(
        estimator="extra_trees",
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
    )
    assert configuration.estimator == "extra_trees"
    assert configuration.n_estimators == 150
    serialized = configuration.model_dump(mode="json")
    assert "n_estimators" in serialized
    assert "learning_rate" not in serialized
    assert "max_iter" not in serialized


def test_hist_gradient_boosting_uses_gradient_parameters():
    configuration = PipelineConfig(
        estimator="hist_gradient_boosting",
        learning_rate=0.1,
        max_iter=150,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42,
    )
    assert configuration.estimator == "hist_gradient_boosting"
    assert configuration.learning_rate == 0.1
    assert configuration.max_iter == 150
    serialized = configuration.model_dump(mode="json")
    assert "learning_rate" in serialized
    assert "max_iter" in serialized
    assert "n_estimators" not in serialized

@pytest.mark.parametrize(
    "missing_parameter",
    ["learning_rate", "max_iter"],
)
def test_hist_gradient_boosting_requires_its_parameters(
    missing_parameter,
):
    configuration = {
        "estimator": "hist_gradient_boosting",
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_depth": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
    }

    configuration.pop(missing_parameter)
    with pytest.raises(ValidationError, match="requires"):
        PipelineConfig.model_validate(configuration)

def test_irrelevant_legacy_parameters_are_removed():
    configuration = valid_proposal()["configuration"]

    # Simulate the older agent output containing every parameter.
    configuration["learning_rate"] = 0.1
    configuration["max_iter"] = 100
    proposal = AgentProposal.model_validate(valid_proposal_with(configuration))
    serialized = proposal.configuration.model_dump(mode="json")
    assert "n_estimators" in serialized
    assert "learning_rate" not in serialized
    assert "max_iter" not in serialized

def valid_proposal_with(configuration):
    proposal_data = valid_proposal()
    proposal_data["configuration"] = configuration
    return proposal_data
