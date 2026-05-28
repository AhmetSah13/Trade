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
            "data_quality_status": ["INSUFFICIENT_DATA", "OK", "OK", "OK"],
            "liquidity_ok": [False, True, True, True],
            "data_warnings": [["INSUFFICIENT_HISTORY"], [], [], []],
        }
    )

    out = add_labels(df, _config(tmp_path))

    assert list(out["label"]) == ["Insufficient Data", "Candidate", "Watchlist", "Avoid"]
    assert out.loc[0, "label_reason"]


def test_low_liquidity_prevents_candidate(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "ticker": ["THIN"],
            "final_score": [95.0],
            "data_quality_status": ["OK"],
            "liquidity_ok": [False],
            "data_warnings": [[]],
        }
    )

    out = add_labels(df, _config(tmp_path))

    assert out.loc[0, "label"] == "Avoid"

