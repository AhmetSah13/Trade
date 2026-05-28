from __future__ import annotations

import pandas as pd

from research_sandbox.benchmark_metrics import compute_benchmark_relative_metrics
from research_sandbox.portfolio_mtm_simulation import _daily_mtm


def _synthetic_trades() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "entry_date": pd.Timestamp("2026-01-01"),
                "exit_date": pd.Timestamp("2026-01-03"),
                "entry_price": 100.0,
                "exit_price": 120.0,
                "net_return": 0.20,
                "score": 1.0,
                "status": "TAKEN",
                "position_weight": 0.5,
            },
            {
                "ticker": "BBB",
                "entry_date": pd.Timestamp("2026-01-02"),
                "exit_date": pd.Timestamp("2026-01-04"),
                "entry_price": 50.0,
                "exit_price": 55.0,
                "net_return": 0.10,
                "score": 1.0,
                "status": "TAKEN",
                "position_weight": 0.5,
            },
        ]
    )


def _synthetic_closes(missing_bbb_midpoint: bool = False) -> pd.DataFrame:
    rows = [
        {"ticker": "AAA", "date": "2026-01-01", "close": 100.0},
        {"ticker": "AAA", "date": "2026-01-02", "close": 110.0},
        {"ticker": "AAA", "date": "2026-01-03", "close": 120.0},
        {"ticker": "AAA", "date": "2026-01-04", "close": 120.0},
        {"ticker": "BBB", "date": "2026-01-02", "close": 50.0},
        {"ticker": "BBB", "date": "2026-01-04", "close": 55.0},
    ]
    if not missing_bbb_midpoint:
        rows.append({"ticker": "BBB", "date": "2026-01-03", "close": 55.0})
    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["date"])
    return out


def test_daily_mtm_marks_open_positions_and_realizes_exits():
    summary, equity, _ = _daily_mtm(
        capacity_trades=_synthetic_trades(),
        closes=_synthetic_closes(),
        max_positions=2,
        scenario="baseline",
    )

    by_date = equity.set_index("date")
    assert summary["missing_mark_count"] == 0
    assert by_date.loc["2026-01-01", "equity"] == 1.0
    assert round(by_date.loc["2026-01-02", "equity"], 6) == 1.05
    assert round(by_date.loc["2026-01-03", "equity_before_exits"], 6) == 1.15
    assert round(by_date.loc["2026-01-03", "cash_after_exits"], 6) == 0.60
    assert round(by_date.loc["2026-01-03", "open_marked_value_after_exits"], 6) == 0.55
    assert round(by_date.loc["2026-01-04", "cash_after_exits"], 6) == 1.15
    assert by_date.loc["2026-01-04", "open_positions_after_exits"] == 0


def test_daily_mtm_missing_close_is_carried_and_counted():
    summary, equity, _ = _daily_mtm(
        capacity_trades=_synthetic_trades(),
        closes=_synthetic_closes(missing_bbb_midpoint=True),
        max_positions=2,
        scenario="baseline",
    )

    by_date = equity.set_index("date")
    assert summary["missing_mark_count"] == 1
    assert by_date.loc["2026-01-03", "missing_marks_cumulative"] == 1
    assert round(by_date.loc["2026-01-03", "open_marked_value_after_exits"], 6) == 0.50
    assert round(by_date.loc["2026-01-03", "equity"], 6) == 1.10


def test_daily_mtm_does_not_exceed_max_position_weight():
    _, equity, _ = _daily_mtm(
        capacity_trades=_synthetic_trades(),
        closes=_synthetic_closes(),
        max_positions=2,
        scenario="baseline",
    )

    assert equity["open_position_weight_sum_before_exits"].max() <= 1.0
    assert equity["open_position_weight_sum_after_exits"].max() <= 1.0
    assert (equity["open_marked_value_before_exits"] > 0).any()


def test_benchmark_relative_metrics_use_exact_date_alignment():
    portfolio = pd.DataFrame(
        [
            {"date": "2026-01-01", "equity": 1.00},
            {"date": "2026-01-02", "equity": 1.10},
            {"date": "2026-01-03", "equity": 1.21},
        ]
    )
    benchmark = pd.DataFrame(
        [
            {"date": "2026-01-01", "close": 100.0},
            {"date": "2026-01-03", "close": 110.0},
        ]
    )

    metrics, active = compute_benchmark_relative_metrics(portfolio, benchmark, benchmark_name="SPY")

    assert metrics["benchmark_alignment"] == "exact_date_no_forward_fill"
    assert metrics["aligned_observation_count"] == 2
    assert metrics["dropped_portfolio_dates_without_benchmark"] == 1
    assert round(metrics["portfolio_total_return"], 6) == 0.21
    assert round(metrics["benchmark_total_return"], 6) == 0.10
    assert active["date"].tolist() == ["2026-01-01", "2026-01-03"]
