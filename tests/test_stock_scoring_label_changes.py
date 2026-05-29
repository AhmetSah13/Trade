from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.label_changes import (
    CHANGE_COLUMNS,
    append_label_changes,
    build_label_changes,
    classify_label_change,
)


def _current(label: str, score: float = 80.0, rank: int = 1, ticker: str = "AAA") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_date": ["2026-05-29"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": [ticker],
            "rank": [rank],
            "final_score": [score],
            "label": [label],
        }
    )


def _history(label: str, score: float = 70.0, rank: int = 3, ticker: str = "AAA") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_date": ["2026-05-28"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": [ticker],
            "rank": [rank],
            "final_score": [score],
            "label": [label],
            "model_version": ["fixture_v1"],
        }
    )


def _metadata() -> dict:
    return {"generated_at": "2026-05-29T00:00:00+00:00", "model_version": "fixture_v2"}


def test_no_previous_history_produces_no_changes() -> None:
    changes = build_label_changes(_current("Candidate"), pd.DataFrame(), _metadata())

    assert list(changes.columns) == CHANGE_COLUMNS
    assert changes.empty


def test_same_label_produces_no_changes() -> None:
    changes = build_label_changes(_current("Watchlist"), _history("Watchlist"), _metadata())

    assert changes.empty


def test_watchlist_to_candidate_change() -> None:
    changes = build_label_changes(_current("Candidate", score=80, rank=1), _history("Watchlist", score=70, rank=3), _metadata())

    assert changes.loc[0, "change_type"] == "ENTERED_CANDIDATE"
    assert changes.loc[0, "score_delta"] == 10.0
    assert changes.loc[0, "rank_delta"] == -2.0


def test_candidate_to_watchlist_change() -> None:
    changes = build_label_changes(_current("Watchlist"), _history("Candidate"), _metadata())

    assert changes.loc[0, "change_type"] == "LEFT_CANDIDATE"


def test_watchlist_to_avoid_change() -> None:
    changes = build_label_changes(_current("Avoid"), _history("Watchlist"), _metadata())

    assert changes.loc[0, "change_type"] == "MOVED_TO_AVOID"


def test_insufficient_data_changes_are_detected() -> None:
    became = build_label_changes(_current("Insufficient Data"), _history("Watchlist"), _metadata())
    recovered = build_label_changes(_current("Watchlist"), _history("Insufficient Data"), _metadata())

    assert became.loc[0, "change_type"] == "BECAME_INSUFFICIENT_DATA"
    assert recovered.loc[0, "change_type"] == "RECOVERED_FROM_INSUFFICIENT_DATA"


def test_append_label_changes_deduplicates_same_change_key(tmp_path: Path) -> None:
    history_path = tmp_path / "score_history.csv"
    changes_path = tmp_path / "label_changes.csv"
    _history("Watchlist").to_csv(history_path, index=False)

    append_label_changes(changes_path, _current("Candidate"), history_path, _metadata())
    changes = append_label_changes(changes_path, _current("Candidate"), history_path, _metadata())

    assert len(changes) == 1
    assert changes.loc[0, "ticker"] == "AAA"


def test_classify_label_change_fallback() -> None:
    assert classify_label_change("Avoid", "Candidate") == "ENTERED_CANDIDATE"
    assert classify_label_change("Watchlist", "Other") == "LABEL_CHANGED_OTHER"
