from __future__ import annotations

import pandas as pd

from research_sandbox.cross_sectional_ranking_v1 import (
    _rank_daily,
    build_features,
    run_one_topn,
)


def _synthetic_universe() -> pd.DataFrame:
    rows = []
    for i in range(130):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        for ticker, slope in [("AAA", 0.6), ("BBB", 0.3), ("CCC", 0.1)]:
            close = 100.0 + slope * i
            rows.append(
                {
                    "ticker": ticker,
                    "date": date,
                    "open": close * 0.99,
                    "high": close * 1.01,
                    "low": close * 0.98,
                    "close": close,
                    "volume": 200000 + (1000 * i),
                }
            )
    return pd.DataFrame(rows)


def _synthetic_benchmark() -> pd.DataFrame:
    rows = []
    for i in range(130):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        close = 100.0 + 0.2 * i
        rows.append(
            {
                "ticker": "SPY",
                "date": date,
                "open": close * 0.99,
                "high": close * 1.01,
                "low": close * 0.98,
                "close": close,
                "volume": 1000000,
            }
        )
    return pd.DataFrame(rows)


def test_no_lookahead_feature_alignment():
    universe = _synthetic_universe()
    benchmark = _synthetic_benchmark()
    feats = build_features(universe, benchmark)
    row = feats[(feats["ticker"] == "AAA") & (feats["date"] == pd.Timestamp("2026-03-02"))].iloc[0]
    assert round(float(row["mom20"]), 6) == round((row["close"] / universe[(universe["ticker"] == "AAA") & (universe["date"] == pd.Timestamp("2026-02-10"))]["close"].iloc[0]) - 1.0, 6)
    assert pd.notna(row["avg_vol20_shifted"])


def test_top_n_selection_deterministic():
    universe = _synthetic_universe()
    benchmark = _synthetic_benchmark()
    feats = build_features(universe, benchmark)
    selected = _rank_daily(feats, top_n=2)
    one_day = selected[selected["date"] == selected["date"].max()].sort_values(["rank", "ticker"])
    assert one_day.iloc[0]["ticker"] == "AAA"
    assert one_day.iloc[1]["ticker"] == "BBB"


def test_turnover_cost_applied_and_equal_weight_sum():
    universe = _synthetic_universe()
    benchmark = _synthetic_benchmark()
    feats = build_features(universe, benchmark)
    metrics, equity, holdings, _ = run_one_topn(feats, universe, benchmark, top_n=2, cost_bps=10.0)
    assert "turnover_avg" in metrics
    assert (pd.to_numeric(equity["turnover"], errors="coerce") >= 0).all()
    by_date = holdings.groupby("date")["weight"].sum()
    assert (by_date <= 1.0 + 1e-9).all()


def test_benchmark_alignment_and_schema_exists():
    universe = _synthetic_universe()
    benchmark = _synthetic_benchmark()
    feats = build_features(universe, benchmark)
    metrics, _, _, yearly = run_one_topn(feats, universe, benchmark, top_n=5, cost_bps=10.0)
    for key in [
        "total_return",
        "cagr",
        "max_drawdown",
        "annualized_volatility",
        "sharpe",
        "benchmark_cagr",
        "excess_cagr",
        "beta",
        "correlation",
    ]:
        assert key in metrics
    assert "year" in yearly.columns
