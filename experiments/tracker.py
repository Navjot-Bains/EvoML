from __future__ import annotations

import hashlib
import json
import sqlite3

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator
from contextlib import contextmanager

def _prepare_record(
    record: dict[str, Any],
) -> tuple[str, str, str | None, str | None, str | None, str, str]:
    """Prepare an experiment record for SQLite storage."""

    if not isinstance(record, dict):
        raise TypeError("Experiment record must be a dictionary.")

    safe_record = {
        key: value
        for key, value in record.items()
        if key != "pipeline"
    }

    safe_record.setdefault(
        "created_at",
        datetime.now(timezone.utc).isoformat(),
    )

    record_json = json.dumps(
        safe_record,
        sort_keys=True,
        default=str,
    )

    record_hash = hashlib.sha256(
        record_json.encode("utf-8")
    ).hexdigest()

    metrics_json = json.dumps(
        safe_record.get("metrics", {}),
        default=str,
    )

    return (
        record_hash,
        safe_record["created_at"],
        safe_record.get("task_type"),
        safe_record.get("target"),
        safe_record.get("model"),
        metrics_json,
        record_json,
    )


class ExperimentTracker:
    """Stores and retrieves experiment history using SQLite."""

    def __init__(
        self,
        db_path: str | Path = "experiments/evoml.db",
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()



    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        """Create, manage, and close a database connection."""

        connection = sqlite3.connect(self.db_path)

        try:
            yield connection
            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()



    def _initialize_database(self) -> None:
        """Create the experiment table and timestamp index."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    task_type TEXT,
                    target TEXT,
                    model TEXT,
                    metrics_json TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_experiments_created_at
                ON experiments(created_at)
                """
            )

    def save_experiment(
        self,
        record: dict[str, Any],
    ) -> int:
        """Save an experiment and return its database ID.

        Saving an identical record more than once does not create duplicates.
        """

        row = _prepare_record(record)

        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO experiments (
                    record_hash,
                    created_at,
                    task_type,
                    target,
                    model,
                    metrics_json,
                    record_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                row,
            )

            saved_record = connection.execute(
                """
                SELECT experiment_id
                FROM experiments
                WHERE record_hash = ?
                """,
                (row[0],),
            ).fetchone()

        if saved_record is None:
            raise RuntimeError("Could not save or retrieve the experiment.")

        return int(saved_record[0])

    def load_history(
        self,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return experiment records from oldest to newest.

        When a limit is supplied, it returns the most recent records.
        """

        if limit is not None and (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
        ):
            raise ValueError("Limit must be a positive integer.")

        with self._connect() as connection:
            if limit is None:
                rows = connection.execute(
                    """
                    SELECT record_json
                    FROM experiments
                    ORDER BY created_at ASC, experiment_id ASC
                    """
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT record_json
                    FROM (
                        SELECT experiment_id, created_at, record_json
                        FROM experiments
                        ORDER BY created_at DESC, experiment_id DESC
                        LIMIT ?
                    )
                    ORDER BY created_at ASC, experiment_id ASC
                    """,
                    (limit,),
                ).fetchall()

        return [json.loads(row[0]) for row in rows]

    def import_jsonl(
        self,
        path: str | Path = "experiments/history.jsonl",
    ) -> int:
        """Import valid JSONL records without duplicating existing records.

        The original JSONL file is never modified or deleted.
        Returns the number of newly imported records.
        """

        source = Path(path)

        if not source.exists():
            return 0

        rows = []

        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()

                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if not isinstance(record, dict):
                    continue

                rows.append(_prepare_record(record))

        if not rows:
            return 0

        with self._connect() as connection:
            cursor = connection.executemany(
                """
                INSERT OR IGNORE INTO experiments (
                    record_hash,
                    created_at,
                    task_type,
                    target,
                    model,
                    metrics_json,
                    record_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            imported_count = cursor.rowcount
        return max(imported_count, 0)
