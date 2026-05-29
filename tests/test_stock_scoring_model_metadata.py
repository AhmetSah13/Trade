from __future__ import annotations

from pathlib import Path

from src.stock_scoring.config import ScoringConfig
from src.stock_scoring.model_metadata import build_model_metadata


def test_build_model_metadata_reflects_config_values(tmp_path: Path) -> None:
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=tmp_path / "tickers.txt",
        data_dir=tmp_path / "data",
        benchmark_dir=tmp_path / "benchmarks",
        output_dir=tmp_path / "out",
        model_version="fixture_v1",
        universe_display_name="Fixture Universe",
        universe_note="Fixture local subset.",
        candidate_threshold=70.0,
        candidate_score_floor=65.0,
        candidate_top_percentile=0.15,
        candidate_min_count=5,
        avoid_threshold=35.0,
    )

    metadata = build_model_metadata(config, "2026-05-29")

    assert metadata["model_name"] == "stock_scoring_read_only_mvp"
    assert metadata["model_version"] == "fixture_v1"
    assert metadata["run_date"] == "2026-05-29"
    assert metadata["universe_display_name"] == "Fixture Universe"
    assert metadata["benchmark"] == "SPY"
    assert metadata["scoring_weights"] == config.factor_weights
    assert metadata["thresholds"]["candidate_threshold"] == 70.0
    assert set(metadata["label_rules"]) == {"Candidate", "Watchlist", "Avoid", "Insufficient Data"}
    assert "no broker" in metadata["forbidden_actions"]
    assert metadata["point_in_time_status"] is None
    assert metadata["survivorship_risk_status"] is None


def test_export_outputs_enriches_model_metadata_with_universe_tracking(tmp_path: Path) -> None:
    import json

    import pandas as pd

    from src.stock_scoring.config import ScoringConfig
    from src.stock_scoring.export import export_outputs

    scores = pd.DataFrame(
        {
            "run_date": ["2026-05-28"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "universe_note": ["Fixture subset."],
            "benchmark": ["SPY"],
            "ticker": ["AAA"],
            "final_score": [80.0],
            "rank": [1],
            "label": ["Candidate"],
            "relative_momentum_score": [90.0],
            "trend_quality_score": [85.0],
            "risk_volatility_score": [70.0],
            "liquidity_score": [95.0],
            "pullback_extension_score": [55.0],
            "benchmark_context_flag": ["BENCHMARK_CONTEXT_NORMAL"],
            "data_quality_status": ["OK"],
            "warning_count": [0],
        }
    )
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path,
    )
    export_outputs(
        tmp_path,
        scores,
        {"items": []},
        {"benchmark": "SPY"},
        {"universe": "fixture"},
        {"model_name": "fixture_model", "model_version": "fixture_v1", "run_date": "2026-05-28"},
        config,
        universe_tickers=["AAA"],
    )
    metadata = json.loads((tmp_path / "model_metadata.json").read_text(encoding="utf-8"))

    assert metadata["point_in_time_status"] == "LOCAL_SNAPSHOT_ONLY"
    assert metadata["survivorship_risk_status"] == "NOT_CONTROLLED"
    assert metadata["universe_tracking_mode"] == "local_snapshot"
