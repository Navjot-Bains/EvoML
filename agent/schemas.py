from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DatasetAssessment(BaseModel):
    """The agent's interpretation of the ML task."""

    model_config = ConfigDict(extra="forbid")

    task_type: Literal["classification", "regression"]
    target: str = Field(min_length=1)
    reasoning: str = Field(min_length=10)
    concerns: list[str]


class PipelineConfig(BaseModel):
    """An allow listed ML pipeline configuration."""

    model_config = ConfigDict(extra="forbid")

    estimator: Literal[
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting"
    ]

    n_estimators: int = Field(ge=50, le=600)
    max_depth: int | None
    min_samples_leaf: int = Field(ge=1, le=20)
    learning_rate: float = Field(gt=0.001, le=0.3)
    max_iter: int = Field(ge=50, le=500)
    random_state: int = Field(ge=0, le=100000)


class AgentProposal(BaseModel):
    """Complete structured response from the EvoML research agent."""

    model_config = ConfigDict(extra="forbid")

    assessment: DatasetAssessment
    configuration: PipelineConfig

    experiment_goal: str = Field(min_length=10)
    rationale: str = Field(min_length=20)

    expected_tradeoffs: list[str]
    next_steps: list[str]
