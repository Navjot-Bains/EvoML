import json
import pytest
from experiments.tracker import ExperimentTracker

def make_record(
    created_at: str = "2026-12-01T10:00:00+00:00",
    accuracy: float = 0.92,
) -> dict:
    return {
        "created_at": created_at,
        "task_type": "classification",
        "target": "species",
        "model": "RandomForestClassifier",
        "metrics": {
            "accuracy": accuracy,
            "f1_weighted": accuracy,
        },
        "configuration": {
            "estimator": "random_forest",
            "n_estimators": 100,
        },
    }


def test_tracker_creates_database(tmp_path):
    db_path = tmp_path / "experiments.db"
    tracker = ExperimentTracker(db_path)
    assert db_path.exists()
    assert tracker.load_history() == []


def test_save_and_load_experiment(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.db")
    record = make_record()

    experiment_id = tracker.save_experiment(record)
    history = tracker.load_history()

    assert experiment_id == 1
    assert len(history) == 1
    assert history[0]["metrics"]["accuracy"] == 0.92
    assert history[0]["configuration"]["n_estimators"] == 100


def test_pipeline_object_is_not_saved(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.db")
    record = make_record()
    record["pipeline"] = object()
    tracker.save_experiment(record)
    saved_record = tracker.load_history()[0]

    assert "pipeline" not in saved_record


def test_duplicate_records_are_not_saved_twice(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.db")
    record = make_record()
    first_id = tracker.save_experiment(record)
    second_id = tracker.save_experiment(record)
    assert first_id == second_id
    assert len(tracker.load_history()) == 1


def test_history_persists_across_tracker_instances(tmp_path):
    db_path = tmp_path / "experiments.db"

    first_tracker = ExperimentTracker(db_path)
    first_tracker.save_experiment(make_record())
    second_tracker = ExperimentTracker(db_path)

    assert len(second_tracker.load_history()) == 1


def test_history_limit_returns_most_recent_records(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.db")

    tracker.save_experiment(
        make_record("2026-12-01T10:00:00+00:00", 0.80)
    )
    tracker.save_experiment(
        make_record("2026-12-02T10:00:00+00:00", 0.85)
    )
    tracker.save_experiment(
        make_record("2026-12-03T10:00:00+00:00", 0.90)
    )

    history = tracker.load_history(limit=2)

    assert len(history) == 2
    assert history[0]["metrics"]["accuracy"] == 0.85
    assert history[1]["metrics"]["accuracy"] == 0.90


def test_import_jsonl_skips_invalid_lines_and_prevents_duplicates(
    tmp_path,
):
    jsonl_path = tmp_path / "history.jsonl"
    db_path = tmp_path / "experiments.db"

    records = [
        make_record("2026-12-01T10:00:00+00:00", 0.80),
        make_record("2026-12-02T10:00:00+00:00", 0.90),
    ]

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

        handle.write("invalid json\n")
        handle.write("\n")

    tracker = ExperimentTracker(db_path)

    imported = tracker.import_jsonl(jsonl_path)
    imported_again = tracker.import_jsonl(jsonl_path)

    assert imported == 2
    assert imported_again == 0
    assert len(tracker.load_history()) == 2


def test_import_missing_jsonl_returns_zero(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.db")

    imported = tracker.import_jsonl(
        tmp_path / "missing.jsonl"
    )

    assert imported == 0


def test_invalid_record_is_rejected(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.db")

    with pytest.raises(TypeError):
        tracker.save_experiment("not a dictionary")


def test_invalid_history_limit_is_rejected(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.db")

    with pytest.raises(ValueError):
        tracker.load_history(limit=0)


def test_history_api_migrates_jsonl_and_preserves_original(tmp_path,monkeypatch,):
    monkeypatch.chdir(tmp_path)

    from experiments.history import load_history, save_experiment

    history_path = tmp_path / "experiments" / "history.jsonl"
    history_path.parent.mkdir(parents=True)

    original_record = make_record()
    original_line = json.dumps(original_record)

    history_path.write_text(
        original_line + "\n",
        encoding="utf-8",
    )

    # loading history imports the original JSONL record into SQLite
    history = load_history()

    assert len(history) == 1
    assert history[0]["metrics"]["accuracy"] == 0.92

    # saving through the existing dashboard API now writes to SQLite
    new_record = make_record(
        created_at="2026-12-02T10:00:00+00:00",
        accuracy=0.95,
    )

    save_experiment(new_record)
    updated_history = load_history()
    assert len(updated_history) == 2

    # The original JSONL archive stays unchanged
    assert history_path.read_text(
        encoding="utf-8"
    ) == original_line + "\n"

    assert (tmp_path / "experiments" / "evoml.db").exists()
