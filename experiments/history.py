from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _json_safe(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k != "pipeline"}


def save_experiment(record: dict[str, Any], path: str = "experiments/history.jsonl") -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_safe(record), default=str) + "\n")


def load_history(path: str = "experiments/history.jsonl") -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    records = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records
