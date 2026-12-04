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

Your job is to analyze dataset information and recommend a
specific machine learning experiment.

Follow these rules:
1. Identify whether the task is classification or regression.
2. Identify the target column.
3. Explain your reasoning and any dataset concerns.
4. Select only an allowed estimator:
   random_forest, extra_trees, or hist_gradient_boosting.
5. Recommend reasonable hyperparameter values.
6. Explain the experiment goal and rationale.
7. Identify expected tradeoffs and useful next steps.
8. Do not generate Python code or execute commands.
9. Return only data matching the provided JSON schema.

For fields that are not relevant to the selected estimator,
provide reasonable values that satisfy the schema.
"""

        user_prompt = f"""
Analyze the following dataset information.

DATASET SUMMARY:
{dataset_summary}

PREVIOUS EXPERIMENTS:
{experiment_history}

Recommend the next machine learning experiment for EvoML.
Keep the response concise and follow the supplied JSON schema.
Do not include lengthy internal reasoning.

 /no_think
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
