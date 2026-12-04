# EvoML — Autonomous ML Optimization Agent

EvoML is a research-inspired project for generating, evaluating, and evolving machine-learning pipelines using execution-grounded feedback.

This repository starts with **Milestone 1: a reliable ML evaluation engine**. The initial version deliberately works without an LLM: it loads a CSV, validates the target, trains a baseline Random Forest, evaluates it on a held-out split, and records a reproducible experiment. Later milestones will add an API-backed research agent and evolutionary operators.

## Current capabilities

- Streamlit dashboard with CSV upload and sample dataset.
- Classification and regression tasks.
- Numeric and categorical preprocessing.
- Random Forest baseline with a reproducible train/validation split.
- Metrics appropriate to the selected task.
- Experiment history persisted as JSONL.
- Unit tests for evaluation and metric behavior.

## Quickstart

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit. Upload a CSV, select the target column and task type, then run the baseline experiment.

## Run tests

```bash
pytest
```

## Project structure

```text
EvoML/
├── agent/                 # Future API-backed planning and code-generation agent
├── dashboard/             # Streamlit UI
├── data/                  # Small demo dataset
├── evaluation/            # Data validation, preprocessing, training, metrics
├── experiments/           # Experiment persistence
├── evolution/             # Future mutation, selection, crossover operators
├── tests/                 # Automated tests
├── config.yaml
├── requirements.txt
└── README.md
```

## Experiment design

The baseline uses a single stratified split for classification and a standard random split for regression. Preprocessing and model fitting happen inside a scikit-learn `Pipeline`, so imputers and encoders are fitted only on the training partition.

The validation score is useful for iteration and model selection, but should not be treated as an unbiased final estimate after many rounds of tuning. A later milestone should add nested validation or reserve a final untouched test set.

## Safety

Milestone 1 trains only built-in scikit-learn estimators; it does not execute generated code. When code execution is added in a future milestone, it should run in an isolated container with strict CPU, memory, time, network, and filesystem limits.

## Roadmap

- [x] M1: dataset ingestion, baseline training, evaluation, experiment history
- [ ] M2: API-backed agent that proposes structured pipeline configurations
- [ ] M3: evolutionary operators (draft, improve, debug, crossover)
- [ ] M4: bounded autonomous experiment loop and best-candidate selection
- [ ] M5: richer dashboard, comparisons, reproducibility reports and benchmarks

## Research inspiration

Inspired by research on execution-feedback-driven ML engineering agents, including the OpenRSI/OpenMLE line of work. EvoML is an independent, smaller implementation and is not the original research system.
