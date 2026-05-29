from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import ExtendedOosValidationConfig, ScoringConfig
from src.stock_scoring.extended_oos_validation import (
    CANDIDATE_RESULT_COLUMNS,
    FREQUENCY_COLUMNS,
    SUMMARY_COLUMNS,
    build_data_quality_report,
    build_frequency_comparison,
    build_extended_oos_summary,
    normalize_frequency_key,
    resolve_oos_window,
    run_extended_oos_validation,
    select_replay_dates_extended,
    update_extended_oos_validation,
)
from src.stock_scoring.historical_score_replay import get_trading_dates
from src.stock_scoring.score_return_validation import FORBIDDEN_LANGUAGE

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]

GENERATED_AT = "2026-01-01T00:00:00+00:00"
VALIDATION_CONFIG = ExtendedOosValidationConfig(enabled=True)


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _trading_dates() -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", "2026-05-28", freq="B")


def _topn_row(*, model: str, run_date: str, cost_bps: int, excess: float, status: str = "COMPLETED") -> dict:
    return {
        "generated_at": GENERATED_AT,
        "ranking_model": model,
        "run_date": run_date,
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": cost_bps,
        "selected_tickers": "AAPL,MSFT,NVDA,AMD,AVGO",
        "selected_count": 5,
        "completed_count": 5 if status == "COMPLETED" else 0,
        "basket_forward_return": excess + 0.01,
        "basket_benchmark_forward_return": 0.01,
        "basket_excess_forward_return": excess,
        "basket_forward_return_after_cost": excess + 0.01,
        "basket_excess_return_after_cost": excess,
        "validation_status": status,
    }


def _detail_rows(model: str, run_date: str) -> list[dict[str, object]]:
    rows = []
    for idx, ticker in enumerate(["AAPL", "MSFT", "NVDA", "AMD", "AVGO"], start=1):
        rows.append(
            {
                "ranking_model": model,
                "run_date": run_date,
                "horizon_days": 60,
                "ticker": ticker,
                "rank_by_model": idx,
                "ranking_score": 90 - idx,
                "forward_return": 0.05,
                "benchmark_forward_return": 0.01,
                "excess_forward_return": 0.04,
                "validation_status": "COMPLETED",
            }
        )
    return rows


def _fixture_inputs(*, include_2024: bool = True) -> dict[str, object]:
    benchmark = pd.DataFrame({"Date": _trading_dates().astype(str)})
    trading_dates = get_trading_dates(benchmark)
    start = pd.Timestamp("2024-01-01") if include_2024 else pd.Timestamp("2025-01-01")
    dates = select_replay_dates_extended(
        trading_dates, start, pd.Timestamp("2026-05-28"), "monthly"
    )
    topn_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for model in [
        "no_risk_no_pullback",
        "momentum_trend_liquidity_equal",
        "liquidity_heavy",
        "production_final_score",
    ]:
        for run_date in dates:
            for cost in (50, 75, 100, 150):
                excess = 0.08 if model != "production_final_score" else 0.01
                topn_rows.append(_topn_row(model=model, run_date=run_date, cost_bps=cost, excess=excess))
            detail_rows.extend(_detail_rows(model, run_date))

    benchmark = pd.DataFrame({"Date": _trading_dates().astype(str)})
    return {
        "ranking_strategy_topn": pd.DataFrame(topn_rows),
        "ranking_strategy_validation_detail": pd.DataFrame(detail_rows),
        "benchmark_prices": benchmark,
        "paper_readiness_gate": pd.DataFrame(
            [
                {
                    "gate_name": "oos_sufficiency_gate",
                    "gate_status": "BLOCKED",
                },
                {
                    "gate_name": "paper_trading_gate",
                    "gate_status": "BLOCKED",
                },
            ]
        ),
        "point_in_time_report": {"point_in_time_mode": "local_snapshot"},
    }


def test_oos_definition_split_is_correct() -> None:
    end = pd.Timestamp("2026-05-28")
    start_2025, _ = resolve_oos_window("oos_2025_plus", data_end=end, replay_start=pd.Timestamp("2022-01-01"))
    start_2024, _ = resolve_oos_window("oos_2024_plus", data_end=end, replay_start=pd.Timestamp("2022-01-01"))
    assert start_2025 == pd.Timestamp("2025-01-01")
    assert start_2024 == pd.Timestamp("2024-01-01")


def test_replay_date_counts_are_deterministic() -> None:
    trading_dates = get_trading_dates(_fixture_inputs()["benchmark_prices"])
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2026-05-28")
    first = {
        normalize_frequency_key(freq): len(select_replay_dates_extended(trading_dates, start, end, freq))
        for freq in ("monthly", "biweekly", "weekly")
    }
    second = {
        normalize_frequency_key(freq): len(select_replay_dates_extended(trading_dates, start, end, freq))
        for freq in ("monthly", "biweekly", "weekly")
    }
    assert first == second
    assert first["weekly"] > first["monthly"]


def test_completed_oos_rebalance_count_is_correct() -> None:
    summary = build_extended_oos_summary(_fixture_inputs(), VALIDATION_CONFIG, GENERATED_AT)
    row = summary[
        (summary["candidate_name"] == "no_risk_no_pullback_skip_negative_benchmark_60d_top5_50bps")
        & (summary["oos_definition"] == "oos_2024_plus")
        & (summary["replay_frequency"] == "monthly")
    ].iloc[0]
    assert int(row["completed_oos_rebalances"]) >= 12


def test_frequency_comparison_columns() -> None:
    summary = build_extended_oos_summary(_fixture_inputs(), VALIDATION_CONFIG, GENERATED_AT)
    frequency = build_frequency_comparison(summary, GENERATED_AT)
    assert list(frequency.columns) == FREQUENCY_COLUMNS
    assert not frequency.empty


def test_data_quality_coverage_report() -> None:
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=Path("data/tickers_sp500.txt"),
        data_dir=Path("data/market_data/sp500"),
        benchmark_dir=Path("data/market_data/benchmarks"),
        output_dir=Path("outputs/scoring"),
        ticker_categories_file=Path("data/ticker_categories.csv"),
    )
    report = build_data_quality_report(
        config=config,
        validation_config=VALIDATION_CONFIG,
        inputs=_fixture_inputs(),
        generated_at=GENERATED_AT,
    )
    assert report["ticker_count"] > 0
    assert "ticker_categories_coverage_rate" in report
    assert "data_quality_blockers" in report


def test_unknown_sector_share_computed() -> None:
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=Path("data/tickers_sp500.txt"),
        data_dir=Path("data/market_data/sp500"),
        benchmark_dir=Path("data/market_data/benchmarks"),
        output_dir=Path("outputs/scoring"),
        ticker_categories_file=Path("data/ticker_categories.csv"),
    )
    report = build_data_quality_report(
        config=config,
        validation_config=VALIDATION_CONFIG,
        inputs=_fixture_inputs(),
        generated_at=GENERATED_AT,
    )
    assert report["unknown_sector_share"] is not None


def test_friction_sensitivity_results_present() -> None:
    results = run_extended_oos_validation(
        config=ScoringConfig(
            universe="fixture",
            benchmark="SPY",
            ticker_file=Path("data/tickers_sp500.txt"),
            data_dir=Path("data/market_data/sp500"),
            benchmark_dir=Path("data/market_data/benchmarks"),
            output_dir=Path("outputs/scoring"),
        ),
        validation_config=VALIDATION_CONFIG,
        inputs=_fixture_inputs(),
        generated_at=GENERATED_AT,
    )
    friction = results["extended_oos_candidate_results"]
    assert friction["test_name"].astype(str).str.startswith("friction_").any()


def test_paper_gate_remains_blocked_when_oos_below_24_on_2025_window() -> None:
    inputs = _fixture_inputs(include_2024=False)
    results = run_extended_oos_validation(
        config=ScoringConfig(
            universe="fixture",
            benchmark="SPY",
            ticker_file=None,
            data_dir=Path("."),
            benchmark_dir=Path("."),
            output_dir=Path("."),
        ),
        validation_config=VALIDATION_CONFIG,
        inputs=inputs,
        generated_at=GENERATED_AT,
    )
    gates = results["extended_oos_readiness_report"]["paper_readiness_gate_update"]
    oos_gate = next(item for item in gates if item["gate_name"] == "oos_sufficiency_gate")
    assert oos_gate["updated_status"] in {"BLOCKED", "WATCH"}


def test_missing_input_produces_valid_empty_report() -> None:
    results = run_extended_oos_validation(
        config=ScoringConfig(
            universe="fixture",
            benchmark="SPY",
            ticker_file=None,
            data_dir=Path("."),
            benchmark_dir=Path("."),
            output_dir=Path("."),
        ),
        validation_config=VALIDATION_CONFIG,
        inputs={},
        generated_at=GENERATED_AT,
    )
    assert results["extended_oos_readiness_report"]["status"] == "INSUFFICIENT_INPUT"
    assert results["extended_oos_summary"].empty


def test_forbidden_language_not_in_report() -> None:
    results = run_extended_oos_validation(
        config=ScoringConfig(
            universe="fixture",
            benchmark="SPY",
            ticker_file=Path("data/tickers_sp500.txt"),
            data_dir=Path("data/market_data/sp500"),
            benchmark_dir=Path("data/market_data/benchmarks"),
            output_dir=Path("outputs/scoring"),
        ),
        validation_config=VALIDATION_CONFIG,
        inputs=_fixture_inputs(),
        generated_at=GENERATED_AT,
    )
    report = results["extended_oos_readiness_report"]
    text = " ".join(
        [
            *(str(item) for item in report.get("oos_expansion_findings", [])),
            *(str(item) for item in report.get("do_not_do_next", [])),
            *(str(item) for item in report.get("limitations", [])),
            report.get("recommended_next_big_step", ""),
            report.get("overall_verdict", ""),
        ]
    ).lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            continue
        assert token not in text


def test_model_scoring_files_are_unchanged_after_extended_oos_run(tmp_path: Path) -> None:
    before = _hashes(PROTECTED_SCORING_FILES)
    inputs = _fixture_inputs()
    for key, value in inputs.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(tmp_path / f"{key}.csv", index=False)
        elif isinstance(value, dict):
            (tmp_path / f"{key}.json").write_text(json.dumps(value), encoding="utf-8")
    (tmp_path / "benchmark_prices.csv").write_text(inputs["benchmark_prices"].to_csv(index=False), encoding="utf-8")

    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=Path("data/tickers_sp500.txt"),
        data_dir=Path("data/market_data/sp500"),
        benchmark_dir=Path("data/market_data/benchmarks"),
        output_dir=tmp_path,
        extended_oos_validation=ExtendedOosValidationConfig(enabled=True),
    )
    update_extended_oos_validation(config, GENERATED_AT)
    after = _hashes(PROTECTED_SCORING_FILES)
    assert before == after
    report = json.loads((tmp_path / "extended_oos_readiness_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "SUCCESS"
    assert list(pd.read_csv(tmp_path / "extended_oos_summary.csv").columns) == SUMMARY_COLUMNS
    assert list(pd.read_csv(tmp_path / "extended_oos_candidate_results.csv").columns) == CANDIDATE_RESULT_COLUMNS
