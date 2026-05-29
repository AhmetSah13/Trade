from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import RankingPortfolioSimulationConfig, ScoringConfig
from src.stock_scoring.ranking_portfolio_simulation import (
    EQUITY_COLUMNS,
    SUMMARY_COLUMNS,
    TRADES_COLUMNS,
    basket_period_return,
    benchmark_period_return,
    build_portfolio_equity,
    build_portfolio_summary,
    build_portfolio_trades,
    compute_turnover,
    filter_topn_frame,
    run_ranking_portfolio_simulation,
    update_ranking_portfolio_simulation,
    _drawdown_series,
)
from src.stock_scoring.score_return_validation import FORBIDDEN_LANGUAGE, VALIDATION_COMPLETED

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]

GENERATED_AT = "2026-01-01T00:00:00+00:00"


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _topn_row(
    *,
    model: str = "liquidity_heavy",
    run_date: str = "2022-01-31",
    horizon: int = 60,
    top_n: int = 5,
    cost_bps: int = 0,
    fwd: float = 0.10,
    bench: float = 0.02,
    tickers: str = "AAA,BBB",
    status: str = VALIDATION_COMPLETED,
) -> dict[str, object]:
    excess = fwd - bench
    round_trip = 2.0 * cost_bps / 10_000.0
    return {
        "generated_at": GENERATED_AT,
        "ranking_model": model,
        "run_date": run_date,
        "horizon_days": horizon,
        "top_n": top_n,
        "cost_bps": cost_bps,
        "selected_tickers": tickers,
        "selected_count": len(tickers.split(",")),
        "completed_count": len(tickers.split(",")),
        "basket_forward_return": fwd,
        "basket_benchmark_forward_return": bench,
        "basket_excess_forward_return": excess,
        "basket_forward_return_after_cost": fwd - round_trip,
        "basket_excess_return_after_cost": excess - round_trip,
        "validation_status": status,
    }


def _topn_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _topn_row(run_date="2022-01-31", fwd=0.10, bench=0.02, tickers="AAA,BBB"),
            _topn_row(run_date="2022-02-28", fwd=0.05, bench=0.01, tickers="BBB,CCC"),
            _topn_row(run_date="2022-03-31", fwd=-0.02, bench=-0.01, tickers="AAA,CCC"),
            _topn_row(run_date="2025-02-28", fwd=0.08, bench=0.03, tickers="AAA,DDD"),
        ]
    )


def _detail_fixture() -> pd.DataFrame:
    rows = []
    for run_date, ticker, fwd, bench in [
        ("2022-01-31", "AAA", 0.12, 0.02),
        ("2022-01-31", "BBB", 0.08, 0.02),
        ("2022-02-28", "BBB", 0.06, 0.01),
        ("2022-02-28", "CCC", 0.04, 0.01),
        ("2025-02-28", "AAA", 0.09, 0.03),
        ("2025-02-28", "DDD", 0.07, 0.03),
    ]:
        rows.append(
            {
                "generated_at": GENERATED_AT,
                "ranking_model": "liquidity_heavy",
                "run_date": run_date,
                "universe": "fixture",
                "benchmark": "SPY",
                "ticker": ticker,
                "horizon_days": 60,
                "rank_by_model": 1,
                "ranking_score": 90.0,
                "production_final_score": 80.0,
                "label": "Watchlist",
                "forward_return": fwd,
                "benchmark_forward_return": bench,
                "excess_forward_return": fwd - bench,
                "validation_status": VALIDATION_COMPLETED,
            }
        )
    return pd.DataFrame(rows)


def test_portfolio_compounding_is_correct() -> None:
    equity = build_portfolio_equity(_topn_fixture(), GENERATED_AT)
    row = equity[
        (equity["ranking_model"] == "liquidity_heavy")
        & (equity["horizon_days"] == 60)
        & (equity["top_n"] == 5)
        & (equity["cost_bps"] == 0)
    ].sort_values("date")
    assert row.iloc[0]["portfolio_value"] == pytest.approx(1.10)
    assert row.iloc[1]["portfolio_value"] == pytest.approx(1.10 * 1.05)
    assert row.iloc[2]["portfolio_value"] == pytest.approx(1.10 * 1.05 * 0.98)


def test_benchmark_compounding_is_correct() -> None:
    equity = build_portfolio_equity(_topn_fixture(), GENERATED_AT)
    row = equity[
        (equity["ranking_model"] == "liquidity_heavy")
        & (equity["cost_bps"] == 0)
    ].sort_values("date")
    assert row.iloc[0]["benchmark_value"] == pytest.approx(1.02)
    assert row.iloc[-1]["benchmark_value"] == pytest.approx(1.02 * 1.01 * 0.99 * 1.03)


def test_drawdown_calculation_is_correct() -> None:
    values = pd.Series([1.0, 1.2, 0.9])
    drawdown = _drawdown_series(values)
    assert drawdown.iloc[0] == pytest.approx(0.0)
    assert drawdown.iloc[1] == pytest.approx(0.0)
    assert drawdown.iloc[2] == pytest.approx(0.9 / 1.2 - 1.0)


def test_turnover_calculation_is_correct() -> None:
    assert compute_turnover(set(), {"AAA", "BBB"}) == pytest.approx(1.0)
    assert compute_turnover({"AAA", "BBB"}, {"AAA", "BBB"}) == pytest.approx(0.0)
    assert compute_turnover({"AAA", "BBB"}, {"BBB", "CCC"}) == pytest.approx(0.5)


def test_equal_weight_basket_return_is_correct() -> None:
    row = pd.Series(_topn_row(fwd=0.10, bench=0.02))
    assert basket_period_return(row) == pytest.approx(0.10)
    assert benchmark_period_return(row) == pytest.approx(0.02)


def test_cost_adjusted_return_is_correct() -> None:
    row = pd.Series(_topn_row(cost_bps=25, fwd=0.10, bench=0.02))
    assert basket_period_return(row) == pytest.approx(0.10 - 0.005)


def test_summary_metrics_are_correct() -> None:
    topn = _topn_fixture()
    equity = build_portfolio_equity(topn, GENERATED_AT)
    summary = build_portfolio_summary(equity, topn, GENERATED_AT)
    row = summary[
        (summary["ranking_model"] == "liquidity_heavy")
        & (summary["horizon_days"] == 60)
        & (summary["top_n"] == 5)
        & (summary["cost_bps"] == 0)
    ].iloc[0]
    assert row["completed_rebalance_count"] == 4
    assert row["total_return"] == pytest.approx(1.10 * 1.05 * 0.98 * 1.08 - 1.0)
    assert row["positive_period_rate"] == pytest.approx(0.75)
    assert pd.notna(row["max_drawdown"])


def test_missing_pending_period_handling_is_deterministic() -> None:
    topn = pd.DataFrame(
        [
            _topn_row(run_date="2022-01-31", status=VALIDATION_COMPLETED),
            _topn_row(run_date="2022-02-28", status="PENDING"),
        ]
    )
    equity = build_portfolio_equity(topn, GENERATED_AT)
    assert len(equity) == 2
    assert pd.isna(equity.iloc[1]["period_return"])
    assert equity.iloc[1]["portfolio_value"] == pytest.approx(equity.iloc[0]["portfolio_value"])
    config = RankingPortfolioSimulationConfig(enabled=True)
    empty = run_ranking_portfolio_simulation(
        topn_df=pd.DataFrame(),
        detail_df=pd.DataFrame(),
        generated_at=GENERATED_AT,
        config=config,
    )
    assert empty["ranking_portfolio_report"]["status"] == "INSUFFICIENT_INPUT"


def test_required_output_columns_exist() -> None:
    config = RankingPortfolioSimulationConfig(enabled=True, horizons=(60,), top_n_values=(5,), cost_bps_values=(0,))
    results = run_ranking_portfolio_simulation(
        topn_df=_topn_fixture(),
        detail_df=_detail_fixture(),
        generated_at=GENERATED_AT,
        config=config,
    )
    assert list(results["ranking_portfolio_equity"].columns) == EQUITY_COLUMNS
    assert list(results["ranking_portfolio_trades"].columns) == TRADES_COLUMNS
    assert list(results["ranking_portfolio_summary"].columns) == SUMMARY_COLUMNS
    trades = build_portfolio_trades(_detail_fixture(), filter_topn_frame(_topn_fixture(), config), GENERATED_AT)
    assert trades.iloc[0]["weight"] == pytest.approx(0.2)


def test_forbidden_language_not_in_report() -> None:
    config = RankingPortfolioSimulationConfig(enabled=True, horizons=(60,), top_n_values=(5,), cost_bps_values=(0,))
    results = run_ranking_portfolio_simulation(
        topn_df=_topn_fixture(),
        detail_df=_detail_fixture(),
        generated_at=GENERATED_AT,
        config=config,
    )
    report = results["ranking_portfolio_report"]
    text_parts = [
        *(str(item) for item in report.get("drawdown_findings", [])),
        *(str(item) for item in report.get("turnover_findings", [])),
        *(str(item) for item in report.get("oos_risk_notes", [])),
        *(str(item) for item in report.get("benchmark_relative_findings", [])),
        *(str(item) for item in report.get("weak_findings", [])),
        *(str(item) for item in report.get("promising_findings", [])),
        *(str(item) for item in report.get("recommended_next_validation", [])),
        *(str(item) for item in report.get("limitations", [])),
        *(str(item) for item in report.get("interpretation_guardrails", [])),
    ]
    report_text = " ".join(text_parts).lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            continue
        assert token not in report_text


def test_model_scoring_files_are_unchanged_after_simulation_run(tmp_path: Path) -> None:
    before = _hashes(PROTECTED_SCORING_FILES)
    topn = _topn_fixture()
    topn.to_csv(tmp_path / "ranking_strategy_topn.csv", index=False)
    _detail_fixture().to_csv(tmp_path / "ranking_strategy_validation_detail.csv", index=False)
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path,
        ranking_portfolio_simulation=RankingPortfolioSimulationConfig(
            enabled=True,
            horizons=(60,),
            top_n_values=(5,),
            cost_bps_values=(0,),
        ),
    )
    update_ranking_portfolio_simulation(config, GENERATED_AT)
    after = _hashes(PROTECTED_SCORING_FILES)
    assert before == after
    report = json.loads((tmp_path / "ranking_portfolio_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "SUCCESS"
