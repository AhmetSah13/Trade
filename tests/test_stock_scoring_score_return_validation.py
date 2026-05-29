from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import ScoreReturnValidationConfig, ScoringConfig
from src.stock_scoring.forward_shadow import OUTCOME_COLUMNS
from src.stock_scoring.score_return_validation import (
    FORBIDDEN_LANGUAGE,
    INTERPRETATION_GUARDRAILS,
    VALIDATION_COMPLETED,
    VALIDATION_DETAIL_COLUMNS,
    VALIDATION_INSUFFICIENT,
    VALIDATION_LIMITATIONS,
    VALIDATION_MISSING_BENCHMARK,
    VALIDATION_MISSING_TICKER,
    VALIDATION_PENDING,
    VALIDATION_SUMMARY_COLUMNS,
    TOPN_PORTFOLIO_COLUMNS,
    build_correlation_summary,
    build_topn_portfolio_validation,
    build_validation_detail,
    build_validation_report,
    build_validation_summary,
    update_score_return_validation,
)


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


def _outcome_row(
    *,
    status: str = "COMPLETED",
    forward_return: float | None = 0.05,
    benchmark_forward_return: float | None = 0.02,
    excess_forward_return: float | None = 0.03,
    score: float = 80.0,
    rank: int = 1,
    label: str = "Candidate",
    ticker: str = "AAA",
    horizon: int = 5,
    run_date: str = "2026-01-02",
) -> dict[str, object]:
    return {
        "run_date": run_date,
        "outcome_generated_at": "2026-01-02T12:00:00+00:00",
        "universe": "fixture",
        "universe_display_name": "Fixture Universe",
        "benchmark": "SPY",
        "ticker": ticker,
        "label_at_run": label,
        "rank_at_run": rank,
        "score_at_run": score,
        "model_version": "fixture_v1",
        "horizon_days": horizon,
        "entry_date": "2026-01-02",
        "outcome_date": "2026-01-07",
        "entry_close": 100.0,
        "outcome_close": 105.0,
        "benchmark_entry_close": 200.0,
        "benchmark_outcome_close": 204.0,
        "forward_return": forward_return,
        "benchmark_forward_return": benchmark_forward_return,
        "excess_forward_return": excess_forward_return,
        "outcome_status": status,
    }


def _history_row(
    *,
    ticker: str = "AAA",
    rank: int = 1,
    score: float = 80.0,
    label: str = "Candidate",
    run_date: str = "2026-01-02",
) -> dict[str, object]:
    return {
        "run_date": run_date,
        "generated_at": "2026-01-02T12:00:00+00:00",
        "universe": "fixture",
        "universe_display_name": "Fixture Universe",
        "benchmark": "SPY",
        "ticker": ticker,
        "rank": rank,
        "final_score": score,
        "label": label,
        "relative_momentum_score": 80.0,
        "trend_quality_score": 80.0,
        "risk_volatility_score": 80.0,
        "liquidity_score": 80.0,
        "pullback_extension_score": 80.0,
        "warning_count": 0,
        "data_quality_status": "OK",
        "model_version": "fixture_v1",
    }


def _market(tmp_path: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    ticker_path = tmp_path / "AAA.csv"
    closes = [100.0 + index for index in range(20)]
    _price_csv(ticker_path, closes)
    benchmark_path = tmp_path / "SPY.csv"
    bench_closes = [200.0 + index for index in range(20)]
    _price_csv(benchmark_path, bench_closes)
    return {"AAA": pd.read_csv(ticker_path, parse_dates=["Date"])}, pd.read_csv(benchmark_path, parse_dates=["Date"])


def test_completed_forward_return_is_mapped_correctly() -> None:
    outcomes = pd.DataFrame([_outcome_row()])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    row = detail.iloc[0]
    assert row["forward_return"] == 0.05
    assert row["validation_status"] == VALIDATION_COMPLETED


def test_benchmark_and_excess_returns_are_mapped_correctly() -> None:
    outcomes = pd.DataFrame([_outcome_row()])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    row = detail.iloc[0]
    assert row["benchmark_forward_return"] == 0.02
    assert row["excess_forward_return"] == 0.03


def test_pending_horizon_is_marked_pending() -> None:
    outcomes = pd.DataFrame([_outcome_row(status="PENDING", forward_return=None, benchmark_forward_return=None, excess_forward_return=None)])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    assert detail.iloc[0]["validation_status"] == VALIDATION_PENDING


def test_missing_ticker_data_status() -> None:
    outcomes = pd.DataFrame([_outcome_row(status="MISSING_DATA", forward_return=None, benchmark_forward_return=None, excess_forward_return=None)])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    assert detail.iloc[0]["validation_status"] == VALIDATION_MISSING_TICKER


def test_missing_benchmark_data_status() -> None:
    outcomes = pd.DataFrame([_outcome_row(benchmark_forward_return=None, excess_forward_return=None)])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    assert detail.iloc[0]["validation_status"] == VALIDATION_MISSING_BENCHMARK


def test_label_group_summary() -> None:
    outcomes = pd.DataFrame(
        [
            _outcome_row(label="Candidate", forward_return=0.10, excess_forward_return=0.05),
            _outcome_row(label="Avoid", ticker="BBB", rank=10, score=20.0, forward_return=-0.02, excess_forward_return=-0.04),
        ]
    )
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    summary = build_validation_summary(detail, "2026-01-02T12:00:00+00:00", top_n_values=(5,))
    label_rows = summary[summary["group_type"] == "label"]
    candidate = label_rows[label_rows["group_name"] == "Candidate"].iloc[0]
    avoid = label_rows[label_rows["group_name"] == "Avoid"].iloc[0]
    assert candidate["average_forward_return"] == 0.10
    assert avoid["average_forward_return"] == -0.02


def test_score_bucket_summary_exists() -> None:
    rows = [
        _outcome_row(ticker=f"T{index}", rank=index + 1, score=float(index + 1) * 10, forward_return=float(index) * 0.01)
        for index in range(10)
    ]
    detail = build_validation_detail(
        outcomes_df=pd.DataFrame(rows),
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    summary = build_validation_summary(detail, "2026-01-02T12:00:00+00:00", top_n_values=(5,))
    buckets = summary[summary["group_type"] == "score_bucket"]
    assert not buckets.empty
    assert "top_10pct" in set(buckets["group_name"])


def test_topn_equal_weight_basket_return() -> None:
    outcomes = pd.DataFrame(
        [
            _outcome_row(ticker="AAA", rank=1, forward_return=0.10, benchmark_forward_return=0.02, excess_forward_return=0.08),
            _outcome_row(ticker="BBB", rank=2, score=70.0, forward_return=0.02, benchmark_forward_return=0.02, excess_forward_return=0.00),
        ]
    )
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    topn = build_topn_portfolio_validation(detail, "2026-01-02T12:00:00+00:00", top_n_values=(2,), cost_bps_values=(0,))
    row = topn.iloc[0]
    assert row["selected_count"] == 2
    assert row["basket_forward_return"] == pytest.approx(0.06)
    assert row["basket_excess_forward_return"] == pytest.approx(0.04)


def test_transaction_cost_after_cost() -> None:
    outcomes = pd.DataFrame([_outcome_row(forward_return=0.05, excess_forward_return=0.03)])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    topn = build_topn_portfolio_validation(detail, "2026-01-02T12:00:00+00:00", top_n_values=(1,), cost_bps_values=(25,))
    row = topn.iloc[0]
    assert row["basket_forward_return_after_cost"] == 0.05 - (2 * 25 / 10_000)
    assert row["basket_excess_return_after_cost"] == 0.03 - (2 * 25 / 10_000)


def test_correlation_summary() -> None:
    rows = [
        _outcome_row(ticker=f"T{index}", rank=index + 1, score=float(index + 1) * 10, forward_return=float(index) * 0.01 + 0.01)
        for index in range(5)
    ]
    detail = build_validation_detail(
        outcomes_df=pd.DataFrame(rows),
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    corr = build_correlation_summary(detail)
    assert corr
    assert corr[0]["pearson_score_forward_return"] is not None
    assert corr[0]["spearman_score_forward_return"] is not None


def test_small_sample_note() -> None:
    outcomes = pd.DataFrame([_outcome_row()])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    summary = build_validation_summary(detail, "2026-01-02T12:00:00+00:00", top_n_values=(1,))
    assert summary.iloc[0]["sample_note"] == "SMALL_SAMPLE"


def test_no_completed_observations_sample_note() -> None:
    outcomes = pd.DataFrame([_outcome_row(status="PENDING", forward_return=None, benchmark_forward_return=None, excess_forward_return=None)])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    summary = build_validation_summary(detail, "2026-01-02T12:00:00+00:00", top_n_values=(1,))
    assert summary.iloc[0]["sample_note"] == "NO_COMPLETED_OBSERVATIONS_YET"


def test_score_history_fallback_computes_completed_returns(tmp_path: Path) -> None:
    market_data, benchmark_df = _market(tmp_path)
    history = pd.DataFrame([_history_row()])
    detail = build_validation_detail(
        outcomes_df=pd.DataFrame(columns=OUTCOME_COLUMNS),
        score_history_df=history,
        market_data=market_data,
        benchmark_df=benchmark_df,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    assert detail.iloc[0]["validation_status"] == VALIDATION_COMPLETED
    assert detail.iloc[0]["forward_return"] == 0.05


def test_insufficient_data_at_entry_status() -> None:
    outcomes = pd.DataFrame([_outcome_row(status="INSUFFICIENT_DATA_AT_ENTRY", label="Insufficient Data", forward_return=None)])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    assert detail.iloc[0]["validation_status"] == VALIDATION_INSUFFICIENT


def test_required_output_columns() -> None:
    assert list(VALIDATION_DETAIL_COLUMNS)
    assert list(VALIDATION_SUMMARY_COLUMNS)
    assert list(TOPN_PORTFOLIO_COLUMNS)


def test_forbidden_language_not_in_module() -> None:
    combined = "\n".join(INTERPRETATION_GUARDRAILS + VALIDATION_LIMITATIONS).lower()
    for term in FORBIDDEN_LANGUAGE:
        if term == "investment advice":
            assert "not investment advice" in combined
            continue
        assert term not in combined


def test_update_score_return_validation_writes_outputs(tmp_path: Path) -> None:
    market_data, benchmark_df = _market(tmp_path)
    outcomes = pd.DataFrame([_outcome_row()])
    outcomes_path = tmp_path / "forward_shadow_outcomes.csv"
    outcomes.to_csv(outcomes_path, index=False)
    history = pd.DataFrame([_history_row()])
    history_path = tmp_path / "score_history.csv"
    history.to_csv(history_path, index=False)
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=Path("."),
        benchmark_dir=Path("."),
        output_dir=tmp_path,
        score_return_validation=ScoreReturnValidationConfig(
            horizons=(5,),
            top_n_values=(1,),
            cost_bps_values=(0, 10),
        ),
    )
    paths = update_score_return_validation(
        config,
        "2026-01-02T12:00:00+00:00",
        outcomes_path,
        history_path,
        market_data,
        benchmark_df,
    )
    assert paths["score_return_validation_detail"].exists()
    assert paths["score_return_validation_summary"].exists()
    assert paths["topn_portfolio_validation"].exists()
    assert paths["score_return_validation_report"].exists()
    report = paths["score_return_validation_report"].read_text(encoding="utf-8")
    assert "interpretation_guardrails" in report


def test_validation_report_contains_guardrails() -> None:
    outcomes = pd.DataFrame([_outcome_row()])
    detail = build_validation_detail(
        outcomes_df=outcomes,
        score_history_df=None,
        market_data=None,
        benchmark_df=None,
        horizons=(5,),
        generated_at="2026-01-02T12:00:00+00:00",
    )
    summary = build_validation_summary(detail, "2026-01-02T12:00:00+00:00", top_n_values=(1,))
    topn = build_topn_portfolio_validation(detail, "2026-01-02T12:00:00+00:00", top_n_values=(1,), cost_bps_values=(0,))
    report = build_validation_report(
        detail,
        summary,
        topn,
        "2026-01-02T12:00:00+00:00",
        ScoreReturnValidationConfig(horizons=(5,), top_n_values=(1,), cost_bps_values=(0,)),
    )
    assert report["interpretation_guardrails"]
    assert report["correlation_summary"]
