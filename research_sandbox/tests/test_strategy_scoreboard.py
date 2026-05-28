from __future__ import annotations

from research_sandbox.strategy_scoreboard import suggested_status


def test_scoreboard_rejects_weak_trade_or_test_pf():
    assert suggested_status({"trade_pf": 0.99, "test_pf": 1.2}) == "REJECT"
    assert suggested_status({"trade_pf": 1.2, "test_pf": 0.99}) == "REJECT"


def test_scoreboard_watches_when_benchmark_missing():
    row = {
        "trade_pf": 1.1,
        "test_pf": 1.1,
        "excess_cagr": "NOT_RUN",
        "portfolio_sharpe": "NOT_RUN",
        "benchmark_sharpe": "NOT_RUN",
    }

    assert suggested_status(row) == "WATCH"


def test_scoreboard_fails_negative_excess_and_lower_sharpe():
    row = {
        "trade_pf": 1.2,
        "test_pf": 1.2,
        "excess_cagr": -0.01,
        "portfolio_sharpe": 0.5,
        "benchmark_sharpe": 0.8,
    }

    assert suggested_status(row) == "FAIL_BENCHMARK_GATE"
