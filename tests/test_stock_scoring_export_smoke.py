from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import ScoringConfig
from src.stock_scoring.export import export_outputs


def test_export_outputs_writes_mvp_files_with_model_metadata(tmp_path: Path) -> None:
    scores = pd.DataFrame(
        {
            "run_date": ["2026-05-28"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "universe_note": ["Local fixture subset."],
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

    categories = tmp_path / "ticker_categories.csv"
    categories.write_text("ticker,category\nAAA,tech\n", encoding="utf-8")
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=Path("."),
        benchmark_dir=Path("."),
        output_dir=tmp_path,
        ticker_categories_file=categories,
    )

    data_dir = tmp_path / "market"
    data_dir.mkdir()
    dates = pd.date_range(start="2026-01-02", periods=30, freq="D")
    aaa = pd.DataFrame(
        {
            "Date": [date.strftime("%Y-%m-%d") for date in dates],
            "Open": [100.0 + index for index in range(len(dates))],
            "High": [100.0 + index for index in range(len(dates))],
            "Low": [100.0 + index for index in range(len(dates))],
            "Close": [100.0 + index for index in range(len(dates))],
            "Volume": [1_000_000] * len(dates),
        }
    )
    spy = aaa.copy()
    spy["Close"] = [200.0 + index for index in range(len(dates))]
    spy.to_csv(data_dir / "SPY.csv", index=False)
    aaa.to_csv(data_dir / "AAA.csv", index=False)
    market_data = {"AAA": pd.read_csv(data_dir / "AAA.csv", parse_dates=["Date"])}
    benchmark_df = pd.read_csv(data_dir / "SPY.csv", parse_dates=["Date"])

    paths = export_outputs(
        tmp_path,
        scores,
        {"items": []},
        {"benchmark": "SPY", "context_flag_descriptions": {"BENCHMARK_CONTEXT_NORMAL": "Normal context."}},
        {"universe": "fixture", "insufficient_tickers": [], "missing_factor_by_ticker": {}},
        {
            "model_name": "fixture_model",
            "model_version": "fixture_v1",
            "factor_groups": ["relative_momentum_score"],
            "scoring_weights": {"relative_momentum_score": 1.0},
            "label_rules": {"Candidate": "Top classification."},
        },
        config,
        market_data,
        benchmark_df,
    )

    assert {path.name for path in paths.values()} == {
        "stock_scores_latest.csv",
        "stock_score_explanations_latest.json",
        "benchmark_context.json",
        "data_quality_report.json",
        "model_metadata.json",
        "score_history.csv",
        "label_changes.csv",
        "sector_breakdown.csv",
        "forward_shadow_registry.csv",
        "forward_shadow_outcomes.csv",
        "label_forward_summary.csv",
        "fundamental_snapshot.csv",
        "fundamental_coverage_report.json",
        "universe_snapshot.json",
        "point_in_time_report.json",
    }
    assert json.loads((tmp_path / "benchmark_context.json").read_text(encoding="utf-8"))["benchmark"] == "SPY"
    quality = json.loads((tmp_path / "data_quality_report.json").read_text(encoding="utf-8"))
    assert "insufficient_tickers" in quality
    exported = pd.read_csv(tmp_path / "stock_scores_latest.csv")
    assert str(exported.loc[0, "rank"]) == "1"
    metadata = json.loads((tmp_path / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model_name"] == "fixture_model"
    assert "factor_groups" in metadata
    assert metadata["point_in_time_status"] == "LOCAL_SNAPSHOT_ONLY"
    assert metadata["survivorship_risk_status"] == "NOT_CONTROLLED"
    history = pd.read_csv(tmp_path / "score_history.csv")
    assert list(history["ticker"]) == ["AAA"]
    assert "model_version" in history.columns
    changes = pd.read_csv(tmp_path / "label_changes.csv")
    assert "change_type" in changes.columns
    sector = pd.read_csv(tmp_path / "sector_breakdown.csv")
    assert list(sector["sector"]) == ["Tech"]
    assert sector.loc[0, "candidate_count"] == 1
    label_summary = pd.read_csv(tmp_path / "label_forward_summary.csv")
    assert "label_at_run" in label_summary.columns
    assert "sample_note" in label_summary.columns
    fundamental_snapshot = pd.read_csv(tmp_path / "fundamental_snapshot.csv")
    assert "fundamental_data_status" in fundamental_snapshot.columns
    coverage = json.loads((tmp_path / "fundamental_coverage_report.json").read_text(encoding="utf-8"))
    assert coverage["input_status"] == "MISSING_INPUT_FILE"
    assert "coverage_rate" in coverage
    universe_snapshot = json.loads((tmp_path / "universe_snapshot.json").read_text(encoding="utf-8"))
    assert universe_snapshot["point_in_time_status"] == "LOCAL_SNAPSHOT_ONLY"
    point_in_time = json.loads((tmp_path / "point_in_time_report.json").read_text(encoding="utf-8"))
    assert point_in_time["survivorship_risk_status"] == "NOT_CONTROLLED"
