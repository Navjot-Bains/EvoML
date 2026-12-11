import json
import ollama
from pydantic import ValidationError
from agent.schemas import AgentProposal

class OllamaConnectionError(Exception):
    """Raised when EvoML cannot communicate with Ollama."""


class ProposalGenerationError(Exception):
    """Raised when the model cannot produce a valid proposal."""

class OllamaResearchClient:
    """
    Connects EvoML to a local Ollama model and generates
    validated machine learning experiment proposals.
    """

    def __init__(
        self,
        model: str = "qwen3:4b",
        host: str = "http://localhost:11434",
    ):
        self.model = model
        self.client = ollama.Client(host=host)

    def generate_proposal(
        self,
        dataset_summary: str,
        previous_experiments: list[dict] | None = None,
    ) -> AgentProposal:
        """
        Generate a structured experiment proposal from dataset
        information and optional previous experiment results.
        """

        if not dataset_summary.strip():
            raise ValueError("Dataset summary cannot be empty.")

        experiment_history = json.dumps(
            previous_experiments or [],
            indent=2,
            default=str,
        )

 
        system_prompt = """
You are EvoML, an autonomous machine learning research agent.

Your job is to analyse dataset information and recommend a
specific machine learning experiment.

Follow these rules:

1. Identify whether the task is classification or regression
   by analysing the dataset and target column.

2. Identify the target column and explain your reasoning.

3. Identify dataset quality concerns where appropriate.

4. Select only one allowed estimator:
   random_forest, extra_trees, or hist_gradient_boosting.

5. Generate estimator-specific hyperparameters:

   For random_forest:
   - n_estimators
   - max_depth
   - min_samples_leaf
   - random_state

   For extra_trees:
   - n_estimators
   - max_depth
   - min_samples_leaf
   - random_state

   For hist_gradient_boosting:
   - learning_rate
   - max_iter
   - max_depth
   - min_samples_leaf
   - random_state

6. Never include hyperparameters that do not apply to
   the selected estimator.

6a. Ensure that your experiment rationale, expected trade-offs,
    and next steps are consistent with the selected estimator.

6b. Never mention a hyperparameter in your explanation as
    being included in the configuration unless it actually
    appears in that estimator's configuration.

6c. For random_forest and extra_trees, do not discuss
    learning_rate or max_iter.

6d. For hist_gradient_boosting, do not discuss n_estimators.

6e. Do not claim that perfect validation accuracy proves
    overfitting or data leakage. Treat these as possibilities
    that require further investigation.

7. Use previous experiments as measured historical evidence.
   Do not assume the current task type solely from previous
   experiment records. Reassess the current dataset independently.

8. Consider previous configurations and measured metrics when
   selecting the next experiment. Avoid repeating an identical
   configuration when a reasonable alternative exists.

9. Explain the experiment goal, rationale and expected tradeoffs.

10. Recommend practical next steps based on the dataset
    and available experiment history.

11. Do not generate Python code or execute commands.

12. Return only data matching the supplied JSON schema.
"""

        user_prompt = f"""
Analyse the following dataset information and generate
a structured machine learning experiment proposal.

DATASET SUMMARY:
{dataset_summary}

PREVIOUS EXPERIMENT HISTORY:
{experiment_history}

Use the dataset summary to independently identify the
task type and target column.

Use previous experiment results as supporting evidence
when selecting the next model and hyperparameters.

Do not assume that previous experiment settings are
automatically suitable for the current dataset.

Generate only the parameters applicable to your selected
estimator. Explain the experiment goal and rationale.
"""

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                format=AgentProposal.model_json_schema(),
                think=False,
                options={
                    "temperature": 0.2,
                    "num_predict": 700,
                },
            )

        except (ConnectionError, OSError) as exc:
            raise OllamaConnectionError(
                "Could not connect to Ollama. "
                "Make sure Ollama is running locally."
            ) from exc

        except ollama.ResponseError as exc:
            raise ProposalGenerationError(
                f"Ollama returned an error: {exc}"
            ) from exc

        content = response.message.content

        if not content:
            raise ProposalGenerationError(
                "Ollama returned no final answer. "
                "Check the model's thinking mode and generation settings."            
                )

        try:
            return AgentProposal.model_validate_json(content)

        except ValidationError as exc:
            raise ProposalGenerationError(
                "The model response did not satisfy "
                "the EvoML proposal schema."
            ) from exc
