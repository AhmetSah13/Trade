from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.config import ScoringConfig
from src.stock_scoring.explainability import build_explanations


def test_explanations_include_read_only_scope_and_drivers(tmp_path: Path) -> None:
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path / "out",
    )
    scored = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "label": ["Candidate"],
            "final_score": [88.0],
            "rank": [1],
            "relative_momentum_score": [100.0],
            "trend_quality_score": [90.0],
            "risk_volatility_score": [80.0],
            "liquidity_score": [100.0],
            "pullback_extension_score": [60.0],
            "relative_momentum_60": [0.1],
            "relative_momentum_20": [0.05],
            "volatility_20": [0.02],
            "avg_volume_20": [500_000],
            "distance_trend_ma": [0.08],
            "pullback_5": [0.01],
            "data_warnings": [[]],
            "label_reason": ["High score."],
        }
    )

    result = build_explanations(scored, config, {"context_flags": ["BENCHMARK_CONTEXT_NORMAL"]}, "2026-05-28")

    assert result["read_only_scope"] == "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE"
    assert result["items"][0]["top_positive_drivers"]
    assert result["items"][0]["human_readable_reason"]
    assert result["items"][0]["model_limitations"]
    blob = str(result).lower()
    assert "buy" not in blob
    assert "sell" not in blob
    assert "recommendation" not in blob


def test_insufficient_data_explanation_has_no_drivers(tmp_path: Path) -> None:
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path / "out",
    )
    scored = pd.DataFrame(
        {
            "ticker": ["BRK.B"],
            "label": ["Insufficient Data"],
            "final_score": [pd.NA],
            "rank": [pd.NA],
            "relative_momentum_score": [pd.NA],
            "trend_quality_score": [pd.NA],
            "risk_volatility_score": [pd.NA],
            "liquidity_score": [pd.NA],
            "pullback_extension_score": [pd.NA],
            "relative_momentum_60": [pd.NA],
            "relative_momentum_20": [pd.NA],
            "volatility_20": [pd.NA],
            "avg_volume_20": [pd.NA],
            "distance_trend_ma": [pd.NA],
            "pullback_5": [pd.NA],
            "data_warnings": [["DATA_MISSING"]],
            "label_reason": ["Missing data."],
        }
    )

    result = build_explanations(scored, config, {"context_flags": ["BENCHMARK_CONTEXT_NORMAL"]}, "2026-05-28")
    item = result["items"][0]

    assert item["top_positive_drivers"] == []
    assert item["top_negative_drivers"] == []
    assert item["missing_data_reason"]
    assert "relative_momentum_60" in item["missing_factors"]
