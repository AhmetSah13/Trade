from __future__ import annotations

import pandas as pd

from src.shadow.cross_sectional_ranking_shadow_strategy import (
    build_features,
    run_shadow_strategy,
)


def _make_universe() -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=130)
    rows = []
    for ticker, slope in [("AAA", 1.0), ("BBB", 0.9), ("CCC", 0.8)]:
        for i, d in enumerate(dates):
            close = 100.0 + slope * i
            rows.append(
                {
                    "ticker": ticker,
                    "date": d,
                    "open": close * 0.99,
                    "high": close * 1.01,
                    "low": close * 0.98,
                    "close": close,
                    "volume": 300_000 + i,
                }
            )
    return pd.DataFrame(rows)


def _make_benchmark(high_vol: bool = False) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=130)
    close = []
    px = 100.0
    for i, _ in enumerate(dates):
        if high_vol and i > 100:
            px = px * (1.04 if i % 2 == 0 else 0.96)
        else:
            px = px * 1.001
        close.append(px)
    return pd.DataFrame(
        {
            "ticker": "SPY",
            "date": dates,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1_000_000,
        }
    )


def test_feature_no_lookahead_basic_alignment() -> None:
    universe = _make_universe()
    benchmark = _make_benchmark()
    features = build_features(universe, benchmark)
    row = features[(features["ticker"] == "AAA") & (features["date"] == pd.Timestamp("2023-03-27"))].iloc[0]
    sub = universe[universe["ticker"] == "AAA"].sort_values("date").reset_index(drop=True)
    idx = sub.index[sub["date"] == pd.Timestamp("2023-03-27")][0]
    expected_mom20 = sub.loc[idx, "close"] / sub.loc[idx - 20, "close"] - 1.0
    assert abs(float(row["mom20"]) - float(expected_mom20)) < 1e-12


def test_deterministic_topn_tie_break() -> None:
    universe = _make_universe()
    benchmark = _make_benchmark()
    universe.loc[universe["ticker"] == "BBB", "close"] = universe.loc[universe["ticker"] == "AAA", "close"].values
    result = run_shadow_strategy(universe, benchmark, top_n=1, rebalance="weekly", overlay="high_vol_no_new_buys")
    assert not result.latest_candidates.empty
    assert result.latest_candidates.iloc[0]["ticker"] == "AAA"


def test_high_vol_overlay_holds_existing_only() -> None:
    universe = _make_universe()
    benchmark = _make_benchmark(high_vol=True)
    result = run_shadow_strategy(universe, benchmark, top_n=10, rebalance="daily", overlay="high_vol_no_new_buys")
    assert result.overlay_active is True
    assert "HOLD_EXISTING_ONLY" in set(result.weekly_rebalance_plan["action"].astype(str))


def test_output_schema_contains_required_columns() -> None:
    universe = _make_universe()
    benchmark = _make_benchmark()
    result = run_shadow_strategy(universe, benchmark, top_n=10, rebalance="weekly", overlay="high_vol_no_new_buys")
    required = {
        "signal_date",
        "ticker",
        "score",
        "rank",
        "relative_momentum_60",
        "mom60",
        "mom20",
        "volatility_20",
        "distance_100dma",
        "pullback5",
        "liquidity_ok",
        "overlay_active",
    }
    assert required.issubset(set(result.latest_candidates.columns))
