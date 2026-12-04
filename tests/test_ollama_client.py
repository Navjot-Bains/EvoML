from types import SimpleNamespace
import pytest
from agent.client import (
    OllamaConnectionError,
    OllamaResearchClient,
    ProposalGenerationError,
)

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


def fake_response(content):
    return SimpleNamespace(
        message=SimpleNamespace(content=content)
    )


def test_generate_valid_proposal(monkeypatch):
    client = OllamaResearchClient()
    expected = valid_proposal()

    def fake_chat(**kwargs):
        assert kwargs["model"] == "qwen3:4b"
        assert "format" in kwargs
        return fake_response(
            __import__("json").dumps(expected)
        )

    monkeypatch.setattr(client.client, "chat", fake_chat)

    result = client.generate_proposal(
        "Dataset with flower measurements and a species target."
    )

    assert result.assessment.target == "species"
    assert result.configuration.estimator == "random_forest"


def test_empty_dataset_summary():
    client = OllamaResearchClient()

    with pytest.raises(ValueError, match="cannot be empty"):
        client.generate_proposal("   ")


def test_invalid_model_response(monkeypatch):
    client = OllamaResearchClient()

    def fake_chat(**kwargs):
        return fake_response('{"unexpected": "response"}')

    monkeypatch.setattr(client.client, "chat", fake_chat)

    with pytest.raises(ProposalGenerationError):
        client.generate_proposal("A sample dataset summary.")


def test_ollama_connection_failure(monkeypatch):
    client = OllamaResearchClient()

    def fake_chat(**kwargs):
        raise ConnectionError("Ollama is unavailable.")

    monkeypatch.setattr(client.client, "chat", fake_chat)

    with pytest.raises(OllamaConnectionError):
        client.generate_proposal("A sample dataset summary.")


def test_ollama_response_error(monkeypatch):
    import ollama

    client = OllamaResearchClient()

    def fake_chat(**kwargs):
        raise ollama.ResponseError("Model not found", status_code=404)

    monkeypatch.setattr(client.client, "chat", fake_chat)

    with pytest.raises(ProposalGenerationError):
        client.generate_proposal("A sample dataset summary.")
