from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.export import export_outputs


def test_export_outputs_writes_four_mvp_files(tmp_path: Path) -> None:
    scores = pd.DataFrame(
        {
            "run_date": ["2026-05-28"],
            "universe": ["fixture"],
            "benchmark": ["SPY"],
            "ticker": ["AAA"],
            "final_score": [88.0],
            "rank": [1],
            "label": ["Candidate"],
            "relative_momentum_score": [100.0],
            "trend_quality_score": [90.0],
            "risk_volatility_score": [80.0],
            "liquidity_score": [100.0],
            "pullback_extension_score": [60.0],
            "benchmark_context_flag": ["BENCHMARK_CONTEXT_NORMAL"],
            "data_quality_status": ["OK"],
            "warning_count": [0],
        }
    )

    paths = export_outputs(
        tmp_path,
        scores,
        {"items": []},
        {"benchmark": "SPY"},
        {"universe": "fixture"},
    )

    assert {path.name for path in paths.values()} == {
        "stock_scores_latest.csv",
        "stock_score_explanations_latest.json",
        "benchmark_context.json",
        "data_quality_report.json",
    }
    assert json.loads((tmp_path / "benchmark_context.json").read_text(encoding="utf-8"))["benchmark"] == "SPY"

