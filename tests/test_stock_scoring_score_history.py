from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.score_history import HISTORY_COLUMNS, append_score_history, build_score_history_rows


def _scores(run_date: str = "2026-05-29", ticker: str = "AAA", score: float = 80.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_date": [run_date],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": [ticker],
            "rank": [1],
            "final_score": [score],
            "label": ["Candidate"],
            "relative_momentum_score": [90.0],
            "trend_quality_score": [85.0],
            "risk_volatility_score": [70.0],
            "liquidity_score": [95.0],
            "pullback_extension_score": [55.0],
            "warning_count": [0],
            "data_quality_status": ["OK"],
        }
    )


def _metadata(version: str = "fixture_v1") -> dict:
    return {"generated_at": "2026-05-29T00:00:00+00:00", "model_version": version}


def test_build_score_history_rows_has_required_columns() -> None:
    rows = build_score_history_rows(_scores(), _metadata())

    assert list(rows.columns) == HISTORY_COLUMNS
    assert rows.loc[0, "model_version"] == "fixture_v1"
    assert str(rows.loc[0, "rank"]) == "1"


def test_append_score_history_creates_file_when_missing(tmp_path: Path) -> None:
    path = tmp_path / "score_history.csv"

    history = append_score_history(path, _scores(), _metadata())

    assert path.exists()
    assert len(history) == 1
    assert pd.read_csv(path).loc[0, "ticker"] == "AAA"


def test_append_score_history_appends_new_rows(tmp_path: Path) -> None:
    path = tmp_path / "score_history.csv"
    append_score_history(path, _scores(ticker="AAA"), _metadata())
    history = append_score_history(path, _scores(ticker="BBB"), _metadata())

    assert len(history) == 2
    assert set(history["ticker"]) == {"AAA", "BBB"}


def test_append_score_history_deduplicates_same_run_key(tmp_path: Path) -> None:
    path = tmp_path / "score_history.csv"
    append_score_history(path, _scores(score=80.0), _metadata("v1"))
    history = append_score_history(path, _scores(score=82.0), _metadata("v2"))

    assert len(history) == 1
    assert history.loc[0, "final_score"] == 82.0
    assert history.loc[0, "model_version"] == "v2"
