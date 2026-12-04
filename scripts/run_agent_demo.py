import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.client import (
    OllamaConnectionError,
    OllamaResearchClient,
    ProposalGenerationError,
)

def main():
    print("Starting EvoML local research agent...")
    print("Model: qwen3:4b")
    print()

    dataset_summary = """
    Dataset name: Iris

    Problem type: Classification
 
    Target column: species

    Number of rows: 150

    Features:
    - sepal_length: numerical
    - sepal_width: numerical
    - petal_length: numerical
    - petal_width: numerical

    Target:
    - species: categorical
    - Three possible classes

    Dataset concerns:
    - Small dataset size
    - Potential differences in feature scales
    - Need to avoid overfitting
    """

    client = OllamaResearchClient()

    try:
        print("Asking Qwen to analyze the dataset...")
        print("This may take a little while on your CPU.")
        print()

        proposal = client.generate_proposal(
            dataset_summary=dataset_summary,
        )
        print("EvoML received a valid experiment proposal.")
        print()
        print(proposal.model_dump_json(indent=2))

    except OllamaConnectionError as exc:
        print(f"Ollama connection problem: {exc}")

    except ProposalGenerationError as exc:
        print(f"Proposal generation problem: {exc}")

    except Exception as exc:
        print(f"Unexpected error: {exc}")


if __name__ == "__main__":
    main()
