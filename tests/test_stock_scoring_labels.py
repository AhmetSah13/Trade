from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.config import ScoringConfig
from src.stock_scoring.label_engine import add_labels


def _config(tmp_path: Path) -> ScoringConfig:
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path / "out",
    )


def test_labels_respect_priority_order(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "ticker": ["NO_DATA", "HIGH", "MID", "LOW"],
            "final_score": [pd.NA, 90.0, 55.0, 20.0],
            "rank": [pd.NA, 1, 2, 4],
            "data_quality_status": ["INSUFFICIENT_DATA", "OK", "OK", "OK"],
            "liquidity_ok": [False, True, True, True],
            "data_warnings": [["INSUFFICIENT_HISTORY"], [], [], []],
            "relative_momentum_score": [pd.NA, 90.0, 50.0, 20.0],
            "trend_quality_score": [pd.NA, 90.0, 50.0, 20.0],
            "risk_volatility_score": [pd.NA, 80.0, 50.0, 20.0],
        }
    )

    out = add_labels(df, _config(tmp_path))

    assert list(out["label"]) == ["Insufficient Data", "Candidate", "Watchlist", "Avoid"]
    assert "history" in out.loc[0, "label_reason"].lower()


def test_low_liquidity_prevents_candidate(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "ticker": ["THIN"],
            "final_score": [95.0],
            "rank": [1],
            "data_quality_status": ["OK"],
            "liquidity_ok": [False],
            "data_warnings": [[]],
            "relative_momentum_score": [95.0],
            "trend_quality_score": [90.0],
            "risk_volatility_score": [80.0],
        }
    )

    out = add_labels(df, _config(tmp_path))

    assert out.loc[0, "label"] == "Avoid"
    assert "Liquidity" in out.loc[0, "label_reason"]


def test_high_scoring_but_high_volatility_is_watchlist(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "ticker": ["VOL"],
            "final_score": [72.0],
            "rank": [1],
            "data_quality_status": ["OK"],
            "liquidity_ok": [True],
            "data_warnings": [[]],
            "relative_momentum_score": [90.0],
            "trend_quality_score": [80.0],
            "risk_volatility_score": [20.0],
        }
    )

    out = add_labels(df, _config(tmp_path))

    assert out.loc[0, "label"] == "Watchlist"
    assert "volatility" in out.loc[0, "label_reason"].lower()


def test_avoid_reason_names_weak_factor(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "ticker": ["WEAK"],
            "final_score": [25.0],
            "rank": [4],
            "data_quality_status": ["OK"],
            "liquidity_ok": [True],
            "data_warnings": [[]],
            "relative_momentum_score": [20.0],
            "trend_quality_score": [25.0],
            "risk_volatility_score": [70.0],
        }
    )

    out = add_labels(df, _config(tmp_path))

    assert out.loc[0, "label"] == "Avoid"
    assert "relative momentum" in out.loc[0, "label_reason"]
