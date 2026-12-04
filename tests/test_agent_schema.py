
import pytest
from pydantic import ValidationError

from agent.schemas import AgentProposal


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
            "learning_rate": 0.1,
            "max_iter": 150,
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


def test_invalid_estimator():
    proposal = valid_proposal()

    proposal["configuration"]["estimator"] = "unknown_model"

    with pytest.raises(ValidationError):
        AgentProposal.model_validate(proposal)


def test_invalid_tree_count():
    proposal = valid_proposal()

    proposal["configuration"]["n_estimators"] = 5000

    with pytest.raises(ValidationError):
        AgentProposal.model_validate(proposal)
