from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from experiments.tracker import ExperimentTracker


DEFAULT_HISTORY_PATH = Path("experiments/history.jsonl")

def _json_safe(record: dict[str, Any]) -> dict[str, Any]:
    """Remove objects that should not be serialized."""

    return {
        key: value
        for key, value in record.items()
        if key != "pipeline"
    }


def _is_default_history_path(path: str | Path) -> bool:
    return Path(path) == DEFAULT_HISTORY_PATH


def save_experiment(
    record: dict[str, Any],
    path: str | Path = DEFAULT_HISTORY_PATH,
) -> int | None:
    """Save an experiment using SQLite by default.

    Custom paths retain the legacy JSONL behavior for compatibility.
    """

    if _is_default_history_path(path):
        tracker = ExperimentTracker()
        tracker.import_jsonl(path)
        return tracker.save_experiment(record)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(_json_safe(record), default=str) + "\n"
        )

    return None


def load_history(
    path: str | Path = DEFAULT_HISTORY_PATH,
) -> list[dict[str, Any]]:
    """Load experiment history from SQLite by default.

    Legacy JSONL records are imported automatically.
    """

    if _is_default_history_path(path):
        tracker = ExperimentTracker()
        tracker.import_jsonl(path)
        return tracker.load_history()

    source = Path(path)

    if not source.exists():
        return []

    records = []

    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if isinstance(record, dict):
                records.append(record)

    return records