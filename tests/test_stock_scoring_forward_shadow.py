from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.config import ForwardShadowConfig, ScoringConfig
from src.stock_scoring.forward_shadow import (
    OUTCOME_COLUMNS,
    OUTCOME_COMPLETED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_MISSING_DATA,
    OUTCOME_PENDING,
    REGISTRY_COLUMNS,
    TRACKING_INSUFFICIENT,
    append_forward_shadow_registry,
    build_registry_rows,
    update_forward_shadow_outcomes,
)


def _scores(run_date: str = "2026-01-02", ticker: str = "AAA") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_date": [run_date],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": [ticker],
            "final_score": [80.0],
            "rank": [1],
            "label": ["Candidate"],
            "data_quality_status": ["OK"],
            "warning_count": [0],
        }
    )


def _metadata() -> dict:
    return {"generated_at": "2026-01-02T12:00:00+00:00", "model_version": "fixture_v1"}


def _price_csv(path: Path, closes: list[float], start: str = "2026-01-02") -> None:
    dates = pd.date_range(start=start, periods=len(closes), freq="D")
    frame = pd.DataFrame(
        {
            "Date": [date.strftime("%Y-%m-%d") for date in dates],
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        }
    )
    frame.to_csv(path, index=False)


def test_append_forward_shadow_registry_creates_file_when_missing(tmp_path: Path) -> None:
    path = tmp_path / "forward_shadow_registry.csv"

    registry = append_forward_shadow_registry(path, _scores(), _metadata())

    assert path.exists()
    assert list(registry.columns) == REGISTRY_COLUMNS
    assert len(registry) == 1


def test_append_forward_shadow_registry_does_not_duplicate_same_run(tmp_path: Path) -> None:
    path = tmp_path / "forward_shadow_registry.csv"
    append_forward_shadow_registry(path, _scores(), _metadata())
    registry = append_forward_shadow_registry(path, _scores(), _metadata())

    assert len(registry) == 1


def test_insufficient_data_tracking_status() -> None:
    scores = _scores()
    scores.loc[0, "label"] = "Insufficient Data"
    scores.loc[0, "final_score"] = pd.NA
    scores.loc[0, "rank"] = pd.NA

    row = build_registry_rows(scores, _metadata()).iloc[0]

    assert row["tracking_status"] == TRACKING_INSUFFICIENT


def test_outcome_pending_when_future_close_missing(tmp_path: Path) -> None:
    ticker_path = tmp_path / "AAA.csv"
    _price_csv(ticker_path, [100.0, 101.0, 102.0])
    market_data = {"AAA": pd.read_csv(ticker_path, parse_dates=["Date"])}
    benchmark_path = tmp_path / "SPY.csv"
    _price_csv(benchmark_path, [200.0, 201.0, 202.0])
    benchmark_df = pd.read_csv(benchmark_path, parse_dates=["Date"])

    registry = build_registry_rows(_scores(run_date="2026-01-02"), _metadata())
    shadow = ForwardShadowConfig(horizons=(5,))
    outcomes = update_forward_shadow_outcomes(
        tmp_path / "forward_shadow_outcomes.csv",
        registry,
        market_data,
        benchmark_df,
        shadow,
        _metadata(),
    )

    row = outcomes.iloc[0]
    assert row["outcome_status"] == OUTCOME_PENDING
    assert pd.isna(row["outcome_close"])


def test_outcome_completed_forward_and_benchmark_returns(tmp_path: Path) -> None:
    ticker_path = tmp_path / "AAA.csv"
    closes = [100.0 + index for index in range(20)]
    _price_csv(ticker_path, closes, start="2026-01-02")
    ticker_df = pd.read_csv(ticker_path, parse_dates=["Date"])
    benchmark_path = tmp_path / "SPY.csv"
    bench_closes = [200.0 + index for index in range(20)]
    _price_csv(benchmark_path, bench_closes, start="2026-01-02")
    benchmark_df = pd.read_csv(benchmark_path, parse_dates=["Date"])

    registry = build_registry_rows(_scores(run_date="2026-01-02"), _metadata())
    shadow = ForwardShadowConfig(horizons=(5,))
    outcomes = update_forward_shadow_outcomes(
        tmp_path / "forward_shadow_outcomes.csv",
        registry,
        {"AAA": ticker_df},
        benchmark_df,
        shadow,
        _metadata(),
    )

    row = outcomes.iloc[0]
    assert row["outcome_status"] == OUTCOME_COMPLETED
    assert row["entry_close"] == 100.0
    assert row["outcome_close"] == 105.0
    assert row["forward_return"] == 0.05
    assert row["benchmark_forward_return"] == 0.025
    assert row["excess_forward_return"] == 0.025


def test_outcome_missing_data_for_unknown_ticker(tmp_path: Path) -> None:
    registry = build_registry_rows(_scores(), _metadata())
    shadow = ForwardShadowConfig(horizons=(5,))
    outcomes = update_forward_shadow_outcomes(
        tmp_path / "forward_shadow_outcomes.csv",
        registry,
        {},
        pd.DataFrame(),
        shadow,
        _metadata(),
    )

    assert outcomes.iloc[0]["outcome_status"] == OUTCOME_MISSING_DATA


def test_insufficient_data_outcome_status(tmp_path: Path) -> None:
    scores = _scores()
    scores.loc[0, "label"] = "Insufficient Data"
    registry = build_registry_rows(scores, _metadata())
    shadow = ForwardShadowConfig(horizons=(5,))
    outcomes = update_forward_shadow_outcomes(
        tmp_path / "forward_shadow_outcomes.csv",
        registry,
        {},
        pd.DataFrame(),
        shadow,
        _metadata(),
    )

    assert outcomes.iloc[0]["outcome_status"] == OUTCOME_INSUFFICIENT


def test_outcome_deduplicates_same_registry_horizon(tmp_path: Path) -> None:
    ticker_path = tmp_path / "AAA.csv"
    _price_csv(ticker_path, [100.0 + index for index in range(20)], start="2026-01-02")
    ticker_df = pd.read_csv(ticker_path, parse_dates=["Date"])
    outcomes_path = tmp_path / "forward_shadow_outcomes.csv"
    registry = build_registry_rows(_scores(run_date="2026-01-02"), _metadata())
    shadow = ForwardShadowConfig(horizons=(5,))

    benchmark_path = tmp_path / "SPY.csv"
    _price_csv(benchmark_path, [200.0 + index for index in range(20)], start="2026-01-02")
    benchmark_df = pd.read_csv(benchmark_path, parse_dates=["Date"])
    update_forward_shadow_outcomes(
        outcomes_path,
        registry,
        {"AAA": ticker_df},
        benchmark_df,
        shadow,
        _metadata(),
    )
    second = update_forward_shadow_outcomes(
        outcomes_path,
        registry,
        {"AAA": ticker_df},
        benchmark_df,
        shadow,
        {"generated_at": "2026-01-03T00:00:00+00:00", "model_version": "fixture_v2"},
    )

    assert len(second) == 1
    assert list(second.columns) == OUTCOME_COLUMNS
