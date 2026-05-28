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
            "data_warnings": [[]],
            "label_reason": ["High score."],
        }
    )

    result = build_explanations(scored, config, {"context_flags": ["BENCHMARK_CONTEXT_NORMAL"]}, "2026-05-28")

    assert result["read_only_scope"] == "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE"
    assert result["items"][0]["top_positive_drivers"]
    assert result["items"][0]["model_limitations"]

