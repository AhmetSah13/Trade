from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import HistoricalScoreReplayConfig, ScoringConfig
from src.stock_scoring.historical_score_replay import (
    HISTORICAL_GUARDRAILS,
    HISTORICAL_LIMITATIONS,
    REPLAY_SCORE_COLUMNS,
    build_historical_replay_report,
    build_replay_scores,
    build_replay_validation_detail,
    clip_dataframe_to_date,
    clip_market_data_to_date,
    normalize_replay_scores,
    resolve_trading_date,
    score_at_replay_date,
    select_replay_dates,
    update_historical_score_replay,
)
from src.stock_scoring.score_return_validation import (
    FORBIDDEN_LANGUAGE,
    VALIDATION_COMPLETED,
    VALIDATION_INSUFFICIENT,
    VALIDATION_PENDING,
    build_topn_portfolio_validation,
    build_validation_summary,
)


def _price_csv(path: Path, closes: list[float], start: str = "2022-01-03") -> None:
    dates = pd.bdate_range(start=start, periods=len(closes))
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


def _fixture_config(tmp_path: Path) -> ScoringConfig:
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path / "outputs",
        min_history_days=20,
        trend_window=20,
        stale_after_days=30,
        min_price=1.0,
        min_avg_volume=1.0,
        historical_score_replay=HistoricalScoreReplayConfig(
            enabled=True,
            start_date="2022-03-01",
            end_date="2022-08-31",
            frequency="M",
            horizons=(5, 20),
            top_n_values=(2,),
            cost_bps_values=(0, 25),
        ),
    )


def _fixture_market(tmp_path: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    closes_a = [100.0 + index * 2.0 for index in range(180)]
    closes_b = [80.0 + index * 0.5 for index in range(180)]
    closes_c = [50.0 + index * 0.1 for index in range(30)]
    closes_spy = [200.0 + index for index in range(180)]

    _price_csv(tmp_path / "AAA.csv", closes_a)
    _price_csv(tmp_path / "BBB.csv", closes_b)
    _price_csv(tmp_path / "CCC.csv", closes_c)
    _price_csv(tmp_path / "SPY.csv", closes_spy)

    market = {
        ticker: pd.read_csv(tmp_path / f"{ticker}.csv", parse_dates=["Date"])
        for ticker in ("AAA", "BBB", "CCC")
    }
    benchmark = pd.read_csv(tmp_path / "SPY.csv", parse_dates=["Date"])
    return market, benchmark


def test_replay_date_selection_is_correct(tmp_path: Path) -> None:
    _, benchmark = _fixture_market(tmp_path)
    trading_dates = pd.to_datetime(benchmark["Date"]).dt.normalize()
    replay_dates = select_replay_dates(
        pd.DatetimeIndex(trading_dates),
        pd.Timestamp("2022-03-01"),
        pd.Timestamp("2022-08-31"),
        "M",
    )
    assert replay_dates
    assert replay_dates == sorted(replay_dates)
    assert all(date <= "2022-08-31" for date in replay_dates)
    assert all(date >= "2022-03-01" for date in replay_dates)


def test_non_trading_date_maps_to_previous_trading_date(tmp_path: Path) -> None:
    _, benchmark = _fixture_market(tmp_path)
    trading_dates = pd.DatetimeIndex(pd.to_datetime(benchmark["Date"]).dt.normalize().unique())
    resolved = resolve_trading_date(pd.Timestamp("2022-07-04"), trading_dates)
    assert resolved <= "2022-07-04"
    assert pd.Timestamp(resolved) in trading_dates


def test_feature_computation_does_not_use_future_data(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    replay_date = "2022-06-30"
    generated_at = "2026-01-01T00:00:00+00:00"

    baseline = score_at_replay_date(replay_date, market, benchmark, config, generated_at)
    altered_market = {
        ticker: df.copy()
        for ticker, df in market.items()
    }
    for ticker, df in altered_market.items():
        future_mask = pd.to_datetime(df["Date"]) > pd.Timestamp(replay_date)
        df.loc[future_mask, "Close"] = df.loc[future_mask, "Close"] * 10.0

    altered = score_at_replay_date(replay_date, altered_market, benchmark, config, generated_at)
    compare_cols = ["final_score", "rank", "label", "relative_momentum_score"]
    pd.testing.assert_frame_equal(
        baseline[compare_cols].reset_index(drop=True),
        altered[compare_cols].reset_index(drop=True),
        check_dtype=False,
    )


def test_historical_replay_score_output_has_required_columns(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    scores = build_replay_scores(config, config.historical_score_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    assert not scores.empty
    assert list(scores.columns) == REPLAY_SCORE_COLUMNS
    assert scores["replay_date"].nunique() >= 3


def test_forward_return_calculation_is_correct(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    scores = build_replay_scores(config, config.historical_score_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    detail = build_replay_validation_detail(
        scores,
        market,
        benchmark,
        (5,),
        "2026-01-01T00:00:00+00:00",
    )
    completed = detail[
        (detail["validation_status"] == VALIDATION_COMPLETED)
        & (detail["ticker"] == "AAA")
        & (detail["horizon_days"] == 5)
    ]
    assert not completed.empty
    row = completed.iloc[0]
    assert row["forward_return"] == pytest.approx(
        float(row["outcome_close"]) / float(row["entry_close"]) - 1.0
    )


def test_benchmark_excess_return_is_correct(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    scores = build_replay_scores(config, config.historical_score_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    detail = build_replay_validation_detail(
        scores,
        market,
        benchmark,
        (5,),
        "2026-01-01T00:00:00+00:00",
    )
    completed = detail[detail["validation_status"] == VALIDATION_COMPLETED].iloc[0]
    assert completed["excess_forward_return"] == pytest.approx(
        float(completed["forward_return"]) - float(completed["benchmark_forward_return"])
    )


def test_topn_basket_equal_weight_calculation_is_correct(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    scores = build_replay_scores(config, config.historical_score_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    detail = build_replay_validation_detail(
        scores,
        market,
        benchmark,
        (5,),
        "2026-01-01T00:00:00+00:00",
    )
    topn = build_topn_portfolio_validation(
        detail,
        "2026-01-01T00:00:00+00:00",
        (2,),
        (0,),
    )
    row = topn[(topn["top_n"] == 2) & (topn["cost_bps"] == 0)].iloc[0]
    run_date = row["run_date"]
    selected = detail[
        (detail["run_date"] == run_date)
        & (detail["horizon_days"] == 5)
        & (detail["validation_status"] == VALIDATION_COMPLETED)
    ].nsmallest(2, "rank")
    expected = float(selected["forward_return"].mean())
    assert row["basket_forward_return"] == pytest.approx(expected)


def test_cost_sensitivity_is_correct(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    scores = build_replay_scores(config, config.historical_score_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    detail = build_replay_validation_detail(
        scores,
        market,
        benchmark,
        (5,),
        "2026-01-01T00:00:00+00:00",
    )
    topn = build_topn_portfolio_validation(
        detail,
        "2026-01-01T00:00:00+00:00",
        (2,),
        (0, 25),
    )
    base = topn[topn["cost_bps"] == 0].iloc[0]
    cost_row = topn[topn["cost_bps"] == 25].iloc[0]
    assert cost_row["basket_forward_return_after_cost"] == pytest.approx(base["basket_forward_return"] - 0.005)


def test_pending_horizon_is_marked_correctly(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    short_replay = HistoricalScoreReplayConfig(
        enabled=True,
        start_date="2022-08-01",
        end_date="2022-08-31",
        frequency="M",
        horizons=(20,),
        top_n_values=(2,),
        cost_bps_values=(0,),
    )
    scores = build_replay_scores(config, short_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    detail = build_replay_validation_detail(
        scores,
        market,
        benchmark,
        (20,),
        "2026-01-01T00:00:00+00:00",
    )
    assert (detail["validation_status"] == VALIDATION_PENDING).any()


def test_insufficient_data_is_marked_correctly(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    scores = build_replay_scores(config, config.historical_score_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    detail = build_replay_validation_detail(
        scores,
        market,
        benchmark,
        (5,),
        "2026-01-01T00:00:00+00:00",
    )
    insufficient = detail[(detail["ticker"] == "CCC") & (detail["validation_status"] == VALIDATION_INSUFFICIENT)]
    assert not insufficient.empty


def test_duplicate_handling_is_deterministic(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    scores = build_replay_scores(config, config.historical_score_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    duplicated = pd.concat([scores, scores.assign(final_score=scores["final_score"] + 1.0)], ignore_index=True)
    normalized = normalize_replay_scores(duplicated)
    keys = normalized[["replay_date", "universe", "benchmark", "ticker"]].astype(str).agg("|".join, axis=1)
    assert keys.is_unique
    rerun = normalize_replay_scores(duplicated.iloc[::-1].reset_index(drop=True))
    pd.testing.assert_frame_equal(normalized, rerun)
    assert float(normalized.loc[normalized["ticker"] == "AAA", "final_score"].iloc[0]) == pytest.approx(
        float(scores.loc[scores["ticker"] == "AAA", "final_score"].iloc[0]) + 1.0
    )


def test_report_contains_guardrails(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    scores = build_replay_scores(config, config.historical_score_replay, market, benchmark, "2026-01-01T00:00:00+00:00")
    detail = build_replay_validation_detail(
        scores,
        market,
        benchmark,
        config.historical_score_replay.horizons,
        "2026-01-01T00:00:00+00:00",
    )
    summary = build_validation_summary(detail, "2026-01-01T00:00:00+00:00", config.historical_score_replay.top_n_values)
    topn = build_topn_portfolio_validation(
        detail,
        "2026-01-01T00:00:00+00:00",
        config.historical_score_replay.top_n_values,
        config.historical_score_replay.cost_bps_values,
    )
    replay_dates = sorted(scores["replay_date"].dropna().unique().tolist())
    report = build_historical_replay_report(
        detail,
        summary,
        topn,
        "2026-01-01T00:00:00+00:00",
        config.historical_score_replay,
        replay_dates,
        ticker_count=len(market),
    )
    assert report["replay_start_date"] == replay_dates[0]
    assert report["replay_end_date"] == replay_dates[-1]
    assert report["replay_frequency"] == "M"
    assert report["replay_date_count"] == len(replay_dates)
    assert report["limitations"] == HISTORICAL_LIMITATIONS
    assert report["interpretation_guardrails"] == HISTORICAL_GUARDRAILS
    assert "correlation_summary" in report
    assert "transaction_cost_summary" in report


def test_report_has_no_forbidden_language(tmp_path: Path) -> None:
    config = _fixture_config(tmp_path)
    market, benchmark = _fixture_market(tmp_path)
    paths = update_historical_score_replay(
        config,
        "2026-01-01T00:00:00+00:00",
        market,
        benchmark,
    )
    report_text = paths["historical_score_replay_report"].read_text(encoding="utf-8").lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            assert "not investment advice" in report_text
            continue
        assert token not in report_text


def test_clip_helpers_respect_replay_date(tmp_path: Path) -> None:
    market, _ = _fixture_market(tmp_path)
    clipped = clip_dataframe_to_date(market["AAA"], "2022-06-15")
    assert pd.to_datetime(clipped["Date"]).max() <= pd.Timestamp("2022-06-15")
    clipped_market = clip_market_data_to_date(market, "2022-06-15")
    assert all(pd.to_datetime(df["Date"]).max() <= pd.Timestamp("2022-06-15") for df in clipped_market.values())
