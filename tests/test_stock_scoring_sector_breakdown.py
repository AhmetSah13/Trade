from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.sector_breakdown import (
    SECTOR_BREAKDOWN_COLUMNS,
    UNKNOWN_SECTOR,
    build_sector_breakdown,
    load_ticker_sector_map,
)


def _scores_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_date": ["2026-05-29", "2026-05-29", "2026-05-29", "2026-05-29"],
            "universe": ["fixture", "fixture", "fixture", "fixture"],
            "universe_display_name": ["Fixture Universe"] * 4,
            "benchmark": ["SPY"] * 4,
            "ticker": ["AAA", "BBB", "CCC", "DDD"],
            "final_score": [90.0, 70.0, 40.0, None],
            "rank": [1, 2, 3, pd.NA],
            "label": ["Candidate", "Watchlist", "Avoid", "Insufficient Data"],
            "relative_momentum_score": [95.0, 60.0, 20.0, None],
            "trend_quality_score": [90.0, 55.0, 25.0, None],
            "risk_volatility_score": [80.0, 50.0, 30.0, None],
            "liquidity_score": [85.0, 70.0, 40.0, 0.0],
            "pullback_extension_score": [50.0, 45.0, 35.0, None],
            "data_quality_status": ["OK", "OK", "WARNING", "INSUFFICIENT_DATA"],
            "warning_count": [0, 1, 2, 1],
        }
    )


def test_load_ticker_sector_map_uses_category_column_and_normalizes_names(tmp_path: Path) -> None:
    categories = tmp_path / "ticker_categories.csv"
    categories.write_text(
        "ticker,category\n"
        "aaa,tech\n"
        "bbb,semiconductors\n"
        "# comment line\n"
        "CCC,healthcare\n",
        encoding="utf-8",
    )

    mapping = load_ticker_sector_map(categories)

    assert mapping["AAA"] == "Tech"
    assert mapping["BBB"] == "Semiconductors"
    assert mapping["CCC"] == "Healthcare"
    assert mapping.get("ZZZ") is None


def test_build_sector_breakdown_unknown_fallback_and_label_counts(tmp_path: Path) -> None:
    categories = tmp_path / "ticker_categories.csv"
    categories.write_text("ticker,category\nAAA,tech\nBBB,tech\n", encoding="utf-8")
    sector_map = load_ticker_sector_map(categories)

    breakdown = build_sector_breakdown(_scores_frame(), sector_map)

    tech = breakdown[breakdown["sector"] == "Tech"].iloc[0]
    unknown = breakdown[breakdown["sector"] == UNKNOWN_SECTOR].iloc[0]

    assert list(breakdown.columns) == SECTOR_BREAKDOWN_COLUMNS
    assert int(tech["ticker_count"]) == 2
    assert int(tech["candidate_count"]) == 1
    assert int(tech["watchlist_count"]) == 1
    assert int(unknown["ticker_count"]) == 2
    assert int(unknown["avoid_count"]) == 1
    assert int(unknown["insufficient_data_count"]) == 1


def test_build_sector_breakdown_average_and_median_scores() -> None:
    sector_map = {"AAA": "Tech", "BBB": "Tech", "CCC": "Tech", "DDD": "Tech"}
    breakdown = build_sector_breakdown(_scores_frame(), sector_map)
    row = breakdown.iloc[0]

    assert row["average_final_score"] == 66.666667
    assert row["median_final_score"] == 70.0
    assert row["average_relative_momentum_score"] == 58.333333
    assert row["average_trend_quality_score"] == 56.666667


def test_top_tickers_by_score_is_deterministic() -> None:
    scores = pd.DataFrame(
        {
            "run_date": ["2026-05-29"] * 4,
            "universe": ["fixture"] * 4,
            "universe_display_name": ["Fixture Universe"] * 4,
            "benchmark": ["SPY"] * 4,
            "ticker": ["BBB", "AAA", "CCC", "DDD"],
            "final_score": [70.0, 90.0, 70.0, 60.0],
            "label": ["Watchlist"] * 4,
            "relative_momentum_score": [60.0, 95.0, 60.0, 50.0],
            "trend_quality_score": [55.0, 90.0, 55.0, 45.0],
            "risk_volatility_score": [50.0, 80.0, 50.0, 40.0],
            "liquidity_score": [70.0, 85.0, 70.0, 65.0],
            "warning_count": [0, 0, 0, 0],
            "data_quality_status": ["OK"] * 4,
        }
    )
    sector_map = {ticker: "Tech" for ticker in ["AAA", "BBB", "CCC", "DDD"]}

    breakdown = build_sector_breakdown(scores, sector_map, top_ticker_count=3)

    assert breakdown.loc[0, "top_tickers_by_score"] == "AAA (90.00); BBB (70.00); CCC (70.00)"


def test_unknown_sector_sorted_last() -> None:
    scores = _scores_frame()
    sector_map = {"AAA": "Tech"}

    breakdown = build_sector_breakdown(scores, sector_map)

    assert list(breakdown["sector"]) == ["Tech", UNKNOWN_SECTOR]
