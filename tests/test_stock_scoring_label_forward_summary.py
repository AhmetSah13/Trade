from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dashboard.views import label_forward_summary as dashboard_label_forward
from src.stock_scoring.label_forward_summary import (
    LABEL_FORWARD_SUMMARY_COLUMNS,
    SAMPLE_NOTE_NO_COMPLETED,
    SAMPLE_NOTE_OK,
    SAMPLE_NOTE_SMALL,
    build_label_forward_summary,
    write_label_forward_summary,
)
from src.stock_scoring.forward_shadow import (
    OUTCOME_COLUMNS,
    OUTCOME_COMPLETED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_MISSING_DATA,
    OUTCOME_PENDING,
)

FORBIDDEN_TERMS = [
    "alpha",
    "profit",
    "guarantee",
    "outperform expected",
    "edge confirmed",
    "best label",
    "winning label",
    "buy",
    "sell",
    "recommendation",
    "performance guarantee",
]


def _outcome_row(
    *,
    label: str = "Candidate",
    horizon: int = 5,
    status: str = OUTCOME_PENDING,
    forward_return: float | None = None,
    benchmark_forward_return: float | None = None,
    excess_forward_return: float | None = None,
    ticker: str = "AAA",
) -> dict[str, object]:
    return {
        "run_date": "2026-01-02",
        "outcome_generated_at": "2026-01-02T12:00:00+00:00",
        "universe": "fixture",
        "universe_display_name": "Fixture Universe",
        "benchmark": "SPY",
        "ticker": ticker,
        "label_at_run": label,
        "rank_at_run": 1,
        "score_at_run": 80.0,
        "model_version": "fixture_v1",
        "horizon_days": horizon,
        "entry_date": "2026-01-02",
        "outcome_date": "2026-01-09" if status == OUTCOME_COMPLETED else pd.NA,
        "entry_close": 100.0,
        "outcome_close": 110.0 if status == OUTCOME_COMPLETED else pd.NA,
        "benchmark_entry_close": 200.0,
        "benchmark_outcome_close": 204.0 if status == OUTCOME_COMPLETED else pd.NA,
        "forward_return": forward_return,
        "benchmark_forward_return": benchmark_forward_return,
        "excess_forward_return": excess_forward_return,
        "outcome_status": status,
    }


def test_empty_outcomes_returns_empty_schema_deterministic() -> None:
    summary = build_label_forward_summary(pd.DataFrame(), "2026-01-02T00:00:00+00:00")

    assert list(summary.columns) == LABEL_FORWARD_SUMMARY_COLUMNS
    assert summary.empty


def test_pending_only_sets_no_completed_sample_note() -> None:
    outcomes = pd.DataFrame([_outcome_row(status=OUTCOME_PENDING), _outcome_row(status=OUTCOME_PENDING, ticker="BBB")])

    summary = build_label_forward_summary(outcomes, "2026-01-02T00:00:00+00:00")

    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["completed_count"] == 0
    assert row["pending_count"] == 2
    assert row["sample_note"] == SAMPLE_NOTE_NO_COMPLETED
    assert pd.isna(row["average_forward_return"])


def test_completed_forward_return_averages_and_medians() -> None:
    outcomes = pd.DataFrame(
        [
            _outcome_row(
                status=OUTCOME_COMPLETED,
                forward_return=0.10,
                benchmark_forward_return=0.02,
                excess_forward_return=0.08,
            ),
            _outcome_row(
                status=OUTCOME_COMPLETED,
                ticker="BBB",
                forward_return=0.30,
                benchmark_forward_return=0.06,
                excess_forward_return=0.24,
            ),
        ]
    )

    summary = build_label_forward_summary(outcomes, "2026-01-02T00:00:00+00:00")
    row = summary.iloc[0]

    assert row["completed_count"] == 2
    assert row["average_forward_return"] == pytest.approx(0.20)
    assert row["median_forward_return"] == pytest.approx(0.20)
    assert row["average_benchmark_forward_return"] == pytest.approx(0.04)
    assert row["median_benchmark_forward_return"] == pytest.approx(0.04)
    assert row["average_excess_forward_return"] == pytest.approx(0.16)
    assert row["median_excess_forward_return"] == pytest.approx(0.16)


def test_grouping_by_label_and_horizon() -> None:
    outcomes = pd.DataFrame(
        [
            _outcome_row(label="Candidate", horizon=5, status=OUTCOME_COMPLETED, forward_return=0.10, benchmark_forward_return=0.02, excess_forward_return=0.08),
            _outcome_row(label="Watchlist", horizon=5, status=OUTCOME_COMPLETED, forward_return=0.05, benchmark_forward_return=0.01, excess_forward_return=0.04),
            _outcome_row(label="Candidate", horizon=20, status=OUTCOME_PENDING),
        ]
    )

    summary = build_label_forward_summary(outcomes, "2026-01-02T00:00:00+00:00")

    assert len(summary) == 3
    candidate_5 = summary[(summary["label_at_run"] == "Candidate") & (summary["horizon_days"] == 5)].iloc[0]
    watchlist_5 = summary[(summary["label_at_run"] == "Watchlist") & (summary["horizon_days"] == 5)].iloc[0]
    candidate_20 = summary[(summary["label_at_run"] == "Candidate") & (summary["horizon_days"] == 20)].iloc[0]

    assert candidate_5["completed_count"] == 1
    assert watchlist_5["completed_count"] == 1
    assert candidate_20["completed_count"] == 0
    assert candidate_20["pending_count"] == 1


def test_positive_observation_rates() -> None:
    outcomes = pd.DataFrame(
        [
            _outcome_row(status=OUTCOME_COMPLETED, forward_return=0.10, benchmark_forward_return=0.02, excess_forward_return=0.08),
            _outcome_row(status=OUTCOME_COMPLETED, ticker="BBB", forward_return=-0.05, benchmark_forward_return=0.01, excess_forward_return=-0.02),
            _outcome_row(status=OUTCOME_COMPLETED, ticker="CCC", forward_return=0.02, benchmark_forward_return=0.03, excess_forward_return=-0.01),
        ]
    )

    summary = build_label_forward_summary(outcomes, "2026-01-02T00:00:00+00:00")
    row = summary.iloc[0]

    assert row["positive_forward_observation_rate"] == pytest.approx(2 / 3)
    assert row["positive_excess_observation_rate"] == pytest.approx(1 / 3)


def test_missing_and_insufficient_counts() -> None:
    outcomes = pd.DataFrame(
        [
            _outcome_row(status=OUTCOME_MISSING_DATA),
            _outcome_row(status=OUTCOME_INSUFFICIENT, ticker="BBB"),
            _outcome_row(status=OUTCOME_PENDING, ticker="CCC"),
        ]
    )

    summary = build_label_forward_summary(outcomes, "2026-01-02T00:00:00+00:00")
    row = summary.iloc[0]

    assert row["missing_data_count"] == 1
    assert row["insufficient_data_count"] == 1
    assert row["pending_count"] == 1
    assert row["total_observations"] == 3


def test_small_sample_note_when_completed_below_threshold() -> None:
    outcomes = pd.DataFrame(
        [
            _outcome_row(
                status=OUTCOME_COMPLETED,
                forward_return=0.10,
                benchmark_forward_return=0.02,
                excess_forward_return=0.08,
            )
        ]
    )

    summary = build_label_forward_summary(outcomes, "2026-01-02T00:00:00+00:00")

    assert summary.iloc[0]["sample_note"] == SAMPLE_NOTE_SMALL


def test_ok_sample_note_when_completed_large_enough() -> None:
    rows = [
        _outcome_row(
            status=OUTCOME_COMPLETED,
            ticker=f"T{i}",
            forward_return=0.01 * i,
            benchmark_forward_return=0.002 * i,
            excess_forward_return=0.008 * i,
        )
        for i in range(1, 7)
    ]
    summary = build_label_forward_summary(pd.DataFrame(rows), "2026-01-02T00:00:00+00:00")

    assert summary.iloc[0]["sample_note"] == SAMPLE_NOTE_OK


def test_write_label_forward_summary_creates_schema_when_empty(tmp_path: Path) -> None:
    path = tmp_path / "label_forward_summary.csv"

    write_label_forward_summary(path, build_label_forward_summary(pd.DataFrame(), "2026-01-02T00:00:00+00:00"))

    written = pd.read_csv(path)
    assert list(written.columns) == LABEL_FORWARD_SUMMARY_COLUMNS
    assert written.empty


def test_required_columns_present() -> None:
    outcomes = pd.DataFrame(
        [_outcome_row(status=OUTCOME_COMPLETED, forward_return=0.1, benchmark_forward_return=0.02, excess_forward_return=0.08)]
    )

    summary = build_label_forward_summary(outcomes, "2026-01-02T00:00:00+00:00")

    assert list(summary.columns) == LABEL_FORWARD_SUMMARY_COLUMNS
    assert int(summary.loc[0, "completed_count"]) == 1
    assert int(summary.loc[0, "horizon_days"]) == 5


def test_forbidden_language_not_in_module_or_dashboard_view() -> None:
    module_paths = [
        Path("src/stock_scoring/label_forward_summary.py"),
        Path("dashboard/views/label_forward_summary.py"),
    ]
    combined = "\n".join(path.read_text(encoding="utf-8").lower() for path in module_paths)
    for term in FORBIDDEN_TERMS:
        assert term not in combined

    assert "gelecekteki piyasa verisi" in dashboard_label_forward.NO_COMPLETED_MESSAGE.lower()
