from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from evaluation.engine import run_baseline
from experiments.history import load_history, save_experiment

st.set_page_config(page_title="EvoML | Experiment Lab", page_icon="🧬", layout="wide")

st.title("🧬 EvoML — Experiment Lab")
st.caption("Milestone 1 · Reproducible baseline training and evaluation")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    use_sample = st.checkbox("Use bundled demo dataset", value=uploaded is None)
    st.divider()
    st.caption("Milestone 1 runs a deterministic Random Forest baseline. The API agent and evolutionary search arrive in later milestones.")

if uploaded is not None and not use_sample:
    try:
        data = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
elif use_sample:
    data = pd.read_csv(ROOT / "data" / "sample_classification.csv")
else:
    st.info("Upload a CSV or select the bundled demo dataset.")
    st.stop()

if data.empty or len(data.columns) < 2:
    st.error("The dataset must have at least one feature column and one target column.")
    st.stop()

st.subheader("Dataset preview")
left, middle, right = st.columns(3)
left.metric("Rows", f"{len(data):,}")
middle.metric("Columns", len(data.columns))
right.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
st.dataframe(data.head(12), use_container_width=True)

st.subheader("Configure baseline")
col1, col2, col3 = st.columns(3)
target = col1.selectbox("Target column", options=list(data.columns), index=len(data.columns) - 1)
task = col2.selectbox("Task type", ["classification", "regression"])
validation_size = col3.slider("Validation split", min_value=0.1, max_value=0.4, value=0.2, step=0.05)

if st.button("Run baseline experiment", type="primary", use_container_width=True):
    with st.spinner("Training and evaluating Random Forest…"):
        try:
            result = run_baseline(
                data, target=target, task_type=task,
                validation_size=validation_size, random_state=42
            )
            save_experiment(result)
            st.session_state["latest_result"] = {
                k: v for k, v in result.items() if k != "pipeline"
            }
            st.success("Experiment completed and saved.")
        except Exception as exc:
            st.error(f"Experiment failed: {exc}")

result = st.session_state.get("latest_result")
if result:
    st.subheader("Latest experiment")
    st.caption(f"{result['model']} · {result['created_at']}")
    metric_cols = st.columns(len(result["metrics"]))
    for col, (name, value) in zip(metric_cols, result["metrics"].items()):
        display = f"{value:.4f}"
        col.metric(name.replace("_", " ").title(), display)
    info_cols = st.columns(4)
    info_cols[0].metric("Training rows", result["train_rows"])
    info_cols[1].metric("Validation rows", result["validation_rows"])
    info_cols[2].metric("Features", result["features"])
    info_cols[3].metric("Runtime (s)", result["runtime_seconds"])

st.divider()
st.subheader("Experiment history")
history = load_history()
if history:
    history_df = pd.DataFrame([
        {
            "created_at": item.get("created_at"),
            "task": item.get("task_type"),
            "target": item.get("target"),
            "model": item.get("model"),
            **item.get("metrics", {}),
            "runtime_seconds": item.get("runtime_seconds"),
        }
        for item in history
    ])
    st.dataframe(history_df.iloc[::-1], use_container_width=True)
else:
    st.info("No saved experiments yet. Run the baseline to create your first record.")
