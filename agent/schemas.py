from typing import Any, Literal
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_serializer,
    model_validator,
)

class DatasetAssessment(BaseModel):
    """The agent's interpretation of the ML task."""

    model_config = ConfigDict(extra="forbid")
    task_type: Literal["classification", "regression"]
    target: str = Field(min_length=1)
    reasoning: str = Field(min_length=10)
    concerns: list[str]

class PipelineConfig(BaseModel):
    """An estimator-specific, allow-listed ML configuration."""

    model_config = ConfigDict(extra="forbid")
    estimator: Literal[
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    ] = Field(
        description=(
            "The selected estimator. Random Forest and Extra Trees "
            "use n_estimators. HistGradientBoosting uses learning_rate "
            "and max_iter instead."
        )
    )

    n_estimators: int | None = Field(
        default=None,
        ge=50,
        le=600,
        description=(
            "Required for random_forest and extra_trees only. "
            "Omit for hist_gradient_boosting."
        ),
    )

    max_depth: int | None = Field(
        description="Maximum tree depth, or null to allow unrestricted depth."
    )

    min_samples_leaf: int = Field(
        ge=1,
        le=20,
        description="Minimum samples required in a leaf.",
    )

    learning_rate: float | None = Field(
        default=None,
        gt=0.001,
        le=0.3,
        description=(
            "Required for hist_gradient_boosting only. "
            "Omit for random_forest and extra_trees."
        ),
    )

    max_iter: int | None = Field(
        default=None,
        ge=50,
        le=500,
        description=(
            "Required for hist_gradient_boosting only. "
            "Omit for random_forest and extra_trees."
        ),
    )

    random_state: int = Field(
        ge=0,
        le=100000,
    )

    @model_validator(mode="before")
    @classmethod
    def remove_irrelevant_parameters(
        cls,
        values: Any,
    ) -> Any:
        """Remove estimator parameters that do not apply.

        This also supports older proposals that included all
        hyperparameters regardless of the selected estimator.
        """

        if not isinstance(values, dict):
            return values

        normalized = dict(values)
        estimator = normalized.get("estimator")

        if estimator in {"random_forest", "extra_trees"}:
            normalized.pop("learning_rate", None)
            normalized.pop("max_iter", None)

        elif estimator == "hist_gradient_boosting":
            normalized.pop("n_estimators", None)

        return normalized

    @model_validator(mode="after")
    def validate_estimator_parameters(self) -> "PipelineConfig":
        """Require the hyperparameters used by the selected estimator."""

        if self.estimator in {"random_forest", "extra_trees"}:
            if self.n_estimators is None:
                raise ValueError(
                    f"{self.estimator} requires n_estimators."
                )

        elif self.estimator == "hist_gradient_boosting":
            if self.learning_rate is None:
                raise ValueError(
                    "hist_gradient_boosting requires learning_rate."
                )

            if self.max_iter is None:
                raise ValueError(
                    "hist_gradient_boosting requires max_iter."
                )

        return self

    @model_serializer(mode="wrap")
    def omit_unused_parameters(
        self,
        handler: Any,
    ) -> dict[str, Any]:
        """Keep unused optional parameters out of serialized configurations."""

        serialized = handler(self)

        return {
            key: value
            for key, value in serialized.items()
            if value is not None
        }


class AgentProposal(BaseModel):
    """Complete structured response from the EvoML research agent."""

    model_config = ConfigDict(extra="forbid")
    assessment: DatasetAssessment
    configuration: PipelineConfig
    experiment_goal: str = Field(min_length=10)
    rationale: str = Field(min_length=20)
    expected_tradeoffs: list[str]
    next_steps: list[str]
