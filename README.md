
# EvoML
**Autonomous ML Optimization Agent**

EvoML is an AI-powered machine learning research project designed to automate and improve machine learning experimentation.

The project combines a locally running AI research agent, a machine learning evaluation engine, and an interactive Streamlit dashboard. Its goal is to make experimentation more systematic by allowing an agent to inspect datasets, propose model configurations, evaluate experimental results, and recommend improvements.

## Project Overview

EvoML is designed around a structured experimentation workflow:

1. **Dataset Inspection:** Analyse uploaded datasets, identify potential machine learning tasks, inspect target variables, and identify data quality concerns.
2. **Experiment Planning:** Use a locally running Qwen model to propose machine learning configurations.
3. **Configuration Validation:** Validate proposed configurations using predefined Pydantic schemas.
4. **Model Evaluation:** Pass validated configurations to the evaluation engine for model training and evaluation.
5. **Result Analysis:** Analyse experiment metrics and compare model performance.
6. **Optimization:** Recommend specific improvements based on previous experimental results.

The objective is to make experiment selection evidence-driven rather than relying on arbitrary model configurations.

## Core Features

### AI Research Agent

The research agent is designed to:

- Inspect datasets and identify suitable prediction tasks.
- Generate structured machine learning configurations.
- Analyse previous experiment results.
- Recommend specific model and hyperparameter improvements.
- Explain the reasoning behind each proposed experiment.
- Pass validated configurations to the evaluation engine.

### Machine Learning Evaluation

The evaluation engine provides the foundation for executing and comparing experiments.

- Classification and regression support.
- Scikit-learn preprocessing pipelines.
- Model training and validation.
- Task-appropriate evaluation metrics.
- Reproducible experiment configurations.

### Interactive Dashboard

The Streamlit dashboard provides an interface for interacting with the EvoML workflow, inspecting datasets, and reviewing experiment results.

## Technology Stack

- **Python:** Core application and machine learning workflow.
- **Ollama:** Local AI model runtime.
- **Qwen3:** Research reasoning and experiment proposals.
- **Pydantic:** Structured output and configuration validation.
- **Scikit-learn:** Model training, preprocessing, and evaluation.
- **Pandas and NumPy:** Dataset processing and analysis.
- **Streamlit:** Interactive dashboard.
- **Pytest:** Automated testing.

## Project Structure

```text
EvoML/
├── agent/          # AI research agent and proposal schemas
├── dashboard/      # Streamlit dashboard
├── data/           # Dataset resources
├── evaluation/     # Model training and evaluation
├── evolution/      # Experiment optimization components
├── experiments/    # Experiment tracking and history
├── tests/          # Automated tests
├── artifacts/      # Generated experiment outputs
├── config.yaml
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Navjot-Bains/EvoML.git
cd EvoML
```

Create a virtual environment:

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Local AI Model Setup

EvoML uses Ollama to run AI models locally without requiring a paid API key.

Install Ollama from:

https://ollama.com/download/windows

Download the Qwen3 4B model:

```powershell
ollama pull qwen3:4b
```

Run the model:

```powershell
ollama run qwen3:4b
```

The model runs locally on the machine. Inference speed depends on available hardware and system memory.

## Running EvoML

Launch the Streamlit dashboard:

```powershell
streamlit run dashboard/app.py
```

Run the automated tests:

```powershell
python -m pytest -v
```

## Experiment Reliability

EvoML uses structured configurations to keep proposed experiments within supported model options.

Model evaluation is separated from AI-generated recommendations. The research agent proposes experiments, while the evaluation engine is responsible for executing them.

Validation metrics help compare experiments, but repeated tuning against the same validation set can introduce selection bias. An untouched test set should be reserved for final performance assessment.

## Local Execution and Privacy

The Qwen model is downloaded and executed locally through Ollama. This avoids paid inference API usage and allows the research agent to operate without sending experiment prompts to an external model provider.

Dataset processing and model evaluation are performed through the local Python environment.

## Research Inspiration

EvoML is inspired by research into AI systems that improve machine learning engineering through experimentation and execution feedback, including the OpenRSI and OpenMLE line of work.

This project is an independent implementation exploring structured AI-driven experimentation, reproducibility, and iterative machine learning optimization.
