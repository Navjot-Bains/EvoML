from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from agent.workflow import EvoMLWorkflow
from evaluation.engine import run_baseline
from experiments.history import load_history, save_experiment


st.set_page_config(
    page_title="EvoML | AI Experiment Lab",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 EvoML | AI Experiment Lab")

st.caption(
    "AI-guided machine learning experimentation "
    "powered by local Qwen3 and scikit-learn."
)


# Dataset selection

with st.sidebar:
    st.header("Dataset")

    uploaded = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
    )

    use_sample = st.checkbox(
        "Use bundled demo dataset",
        value=uploaded is None,
    )

    st.divider()

    st.caption(
        "AI proposals are generated locally through Ollama. "
        "Generation time depends on available hardware."
    )


if uploaded is not None and not use_sample:
    try:
        data = pd.read_csv(uploaded)
        dataset_name = uploaded.name

    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()

elif use_sample:
    sample_path = ROOT / "data" / "sample_classification.csv"

    try:
        data = pd.read_csv(sample_path)
        dataset_name = sample_path.name

    except Exception as exc:
        st.error(f"Could not load sample dataset: {exc}")
        st.stop()

else:
    st.info("Upload a CSV or select the bundled demo dataset.")
    st.stop()


if data.empty or len(data.columns) < 2:
    st.error(
        "The dataset must contain at least one feature "
        "column and one target column."
    )
    st.stop()


workflow = EvoMLWorkflow()

dataset_fingerprint = workflow.dataset_fingerprint(data)


# Reset proposals when the selected dataset changes.
if st.session_state.get("active_dataset_fingerprint") != dataset_fingerprint:
    st.session_state["active_dataset_fingerprint"] = dataset_fingerprint
    st.session_state["ai_proposal_result"] = None
    st.session_state["latest_ai_result"] = None
    st.session_state["latest_baseline_result"] = None


# Dataset overview

st.subheader("Dataset overview")

left, middle, right = st.columns(3)

left.metric("Rows", f"{len(data):,}")
middle.metric("Columns", len(data.columns))
right.metric(
    "Missing cells",
    f"{int(data.isna().sum().sum()):,}",
)

st.dataframe(
    data.head(12),
    use_container_width=True,
)

# AI research agent

st.divider()

st.header("AI research agent")

st.write(
    "Ask EvoML to analyse the selected dataset and propose "
    "a machine learning experiment. Review the proposal "
    "before approving execution."
)

if st.button(
    "Generate AI proposal",
    type="primary",
    use_container_width=True,
    key="generate_ai_proposal",
):
    with st.spinner(
        "EvoML is inspecting the dataset and asking local Qwen3 "
        "to generate an experiment proposal..."
    ):
        try:
            proposal_result = workflow.generate_proposal_from_dataframe(
                dataframe=data,
            )

            st.session_state["ai_proposal_result"] = proposal_result
            st.session_state["latest_ai_result"] = None

            st.success("AI proposal generated and validated.")

        except Exception as exc:
            st.error(f"Could not generate AI proposal: {exc}")


proposal_result = st.session_state.get("ai_proposal_result")


if proposal_result is not None:
    proposal = proposal_result["proposal"]
    assessment = proposal.assessment
    configuration = proposal.configuration

    st.subheader("Dataset assessment")

    assessment_col1, assessment_col2 = st.columns(2)

    assessment_col1.metric(
        "Predicted task",
        assessment.task_type.title(),
    )

    assessment_col2.metric(
        "AI-selected target",
        assessment.target,
    )

    st.markdown("**AI reasoning**")
    st.write(assessment.reasoning)

    if assessment.concerns:
        st.warning("Dataset concerns identified by EvoML")

        for concern in assessment.concerns:
            st.write(f"- {concern}")

    else:
        st.info("The agent did not identify specific data quality concerns.")

    st.divider()

    st.subheader("Proposed experiment")

    st.markdown("**Experiment goal**")
    st.write(proposal.experiment_goal)

    st.markdown("**AI rationale**")
    st.write(proposal.rationale)

    st.markdown("**Proposed model configuration**")
    st.json(configuration.model_dump(mode="json"))

    st.markdown("**Expected trade-offs**")

    for tradeoff in proposal.expected_tradeoffs:
        st.write(f"- {tradeoff}")

    st.markdown("**Suggested next steps**")

    for next_step in proposal.next_steps:
        st.write(f"- {next_step}")

    previous_experiments = proposal_result["previous_experiments"]

    with st.expander(
        f"Previous experiments considered by EvoML ({len(previous_experiments)})"
    ):
        if previous_experiments:
            previous_rows = [
                {
                    "created_at": item.get("created_at"),
                    "model": item.get("model"),
                    "metrics": item.get("metrics", {}),
                    "goal": item.get("experiment_goal", "Previous experiment"),
                }
                for item in previous_experiments
            ]

            st.dataframe(
                pd.DataFrame(previous_rows),
                use_container_width=True,
            )

        else:
            st.info(
                "No previous experiments were found for this dataset. "
                "This proposal establishes the starting point."
            )

    st.divider()

    st.subheader("Experiment approval")

    st.info(
        "Review the assessment and configuration above. "
        "The model will only train after you approve this proposal."
    )

    if st.button(
        "Approve and run AI experiment",
        type="primary",
        use_container_width=True,
        key="approve_ai_experiment",
    ):
        with st.spinner(
            "EvoML is executing the approved configuration "
            "and measuring model performance..."
        ):
            try:
                result = workflow.run_proposal(
                    dataframe=data,
                    proposal_result=proposal_result,
                    dataset_name=dataset_name,
                )

                st.session_state["latest_ai_result"] = {
                    "experiment": result["experiment"],
                    "experiment_id": result["experiment_id"],
                    "proposal": proposal,
                }

                st.success(
                    f"AI experiment completed and saved. "
                    f"Experiment ID: {result['experiment_id']}"
                )

            except Exception as exc:
                st.error(f"AI experiment failed: {exc}")


# Latest AI experiment results

latest_ai_result = st.session_state.get("latest_ai_result")

if latest_ai_result:
    st.divider()

    st.header("AI experiment results")

    experiment = latest_ai_result["experiment"]

    st.caption(
        f"Experiment #{latest_ai_result['experiment_id']} · "
        f"{experiment['model']} · {experiment['created_at']}"
    )

    metric_columns = st.columns(len(experiment["metrics"]))

    for column, (name, value) in zip(
        metric_columns,
        experiment["metrics"].items(),
    ):
        column.metric(
            name.replace("_", " ").title(),
            f"{value:.4f}",
        )

    details = st.columns(4)

    details[0].metric("Training rows", experiment["train_rows"])
    details[1].metric("Validation rows", experiment["validation_rows"])
    details[2].metric("Features", experiment["features"])
    details[3].metric("Runtime (s)", experiment["runtime_seconds"])

    st.subheader("Agent recommendations")

    for next_step in latest_ai_result["proposal"].next_steps:
        st.write(f"- {next_step}")


# Manual baseline

st.divider()

with st.expander("Manual baseline experiment", expanded=False):
    st.write(
        "Run a conventional Random Forest baseline without "
        "generating an AI proposal."
    )

    baseline_col1, baseline_col2, baseline_col3 = st.columns(3)

    baseline_target = baseline_col1.selectbox(
        "Target column",
        options=list(data.columns),
        index=len(data.columns) - 1,
        key="baseline_target",
    )

    baseline_task = baseline_col2.selectbox(
        "Task type",
        ["classification", "regression"],
        key="baseline_task",
    )

    validation_size = baseline_col3.slider(
        "Validation split",
        min_value=0.1,
        max_value=0.4,
        value=0.2,
        step=0.05,
        key="baseline_validation_size",
    )

    if st.button(
        "Run manual baseline",
        use_container_width=True,
        key="run_manual_baseline",
    ):
        with st.spinner("Training and evaluating Random Forest..."):
            try:
                result = run_baseline(
                    df=data,
                    target=baseline_target,
                    task_type=baseline_task,
                    validation_size=validation_size,
                    random_state=42,
                )

                baseline_record = {
                    key: value
                    for key, value in result.items()
                    if key != "pipeline"
                }

                baseline_record.update(
                    {
                        "dataset_name": dataset_name,
                        "dataset_fingerprint": dataset_fingerprint,
                        "experiment_source": "manual_baseline",
                        "configuration": {
                            "estimator": "random_forest",
                            "n_estimators": 200,
                            "max_depth": None,
                            "min_samples_leaf": 1,
                            "random_state": 42,
                        },
                    }
                )

                experiment_id = save_experiment(baseline_record)

                st.session_state["latest_baseline_result"] = {
                    **baseline_record,
                    "experiment_id": experiment_id,
                }

                st.success(
                    f"Baseline completed and saved. "
                    f"Experiment ID: {experiment_id}"
                )

            except Exception as exc:
                st.error(f"Baseline experiment failed: {exc}")


latest_baseline = st.session_state.get("latest_baseline_result")

if latest_baseline:
    st.subheader("Latest manual baseline")

    st.caption(
        f"Experiment #{latest_baseline['experiment_id']} · "
        f"{latest_baseline['model']}"
    )

    columns = st.columns(len(latest_baseline["metrics"]))

    for column, (name, value) in zip(
        columns,
        latest_baseline["metrics"].items(),
    ):
        column.metric(
            name.replace("_", " ").title(),
            f"{value:.4f}",
        )



# Persistent experiment history

st.divider()

st.header("Persistent experiment history")

history = load_history()

if history:
    history_rows = []

    for item in history:
        history_rows.append(
            {
                "created_at": item.get("created_at"),
                "source": item.get("experiment_source", "legacy"),
                "dataset": item.get("dataset_name", "Unknown"),
                "task": item.get("task_type"),
                "target": item.get("target"),
                "model": item.get("model"),
                **(item.get("metrics") or {}),
                "runtime_seconds": item.get("runtime_seconds"),
            }
        )

    history_df = pd.DataFrame(history_rows)

    st.caption(f"{len(history_df)} saved experiments")

    st.dataframe(
        history_df.iloc[::-1],
        use_container_width=True,
    )

else:
    st.info(
        "No experiments have been saved yet. "
        "Generate an AI proposal or run a baseline experiment."
    )
