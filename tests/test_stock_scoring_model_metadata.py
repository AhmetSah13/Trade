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
