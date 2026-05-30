from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import (
    DataExpansionReviewConfig,
    HistoricalMembershipBatchConfig,
    HistoricalMembershipCurationConfig,
    HistoricalMembershipWorkQueueConfig,
    HistoricalScoreReplayConfig,
    KapEventResearchConfig,
    ManualDryRunDesignConfig,
    ScoringConfig,
)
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
        "score_return_validation_summary.csv",
        "score_return_validation_detail.csv",
        "topn_portfolio_validation.csv",
        "score_return_validation_report.json",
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
    validation_summary = pd.read_csv(tmp_path / "score_return_validation_summary.csv")
    assert "group_type" in validation_summary.columns
    validation_detail = pd.read_csv(tmp_path / "score_return_validation_detail.csv")
    assert "validation_status" in validation_detail.columns
    topn_validation = pd.read_csv(tmp_path / "topn_portfolio_validation.csv")
    assert "top_n" in topn_validation.columns
    validation_report = json.loads((tmp_path / "score_return_validation_report.json").read_text(encoding="utf-8"))
    assert "correlation_summary" in validation_report
    fundamental_snapshot = pd.read_csv(tmp_path / "fundamental_snapshot.csv")
    assert "fundamental_data_status" in fundamental_snapshot.columns
    coverage = json.loads((tmp_path / "fundamental_coverage_report.json").read_text(encoding="utf-8"))
    assert coverage["input_status"] == "MISSING_INPUT_FILE"
    assert "coverage_rate" in coverage
    universe_snapshot = json.loads((tmp_path / "universe_snapshot.json").read_text(encoding="utf-8"))
    assert universe_snapshot["point_in_time_status"] == "LOCAL_SNAPSHOT_ONLY"
    point_in_time = json.loads((tmp_path / "point_in_time_report.json").read_text(encoding="utf-8"))
    assert point_in_time["survivorship_risk_status"] == "NOT_CONTROLLED"


def test_export_outputs_writes_historical_replay_when_enabled(tmp_path: Path) -> None:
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
    data_dir = tmp_path / "market"
    data_dir.mkdir()
    closes = [100.0 + index for index in range(180)]
    dates = pd.bdate_range(start="2022-01-03", periods=len(closes))
    aaa = pd.DataFrame(
        {
            "Date": [date.strftime("%Y-%m-%d") for date in dates],
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        }
    )
    spy = aaa.copy()
    spy["Close"] = [200.0 + index for index in range(len(closes))]
    aaa.to_csv(data_dir / "AAA.csv", index=False)
    spy.to_csv(data_dir / "SPY.csv", index=False)
    market_data = {"AAA": pd.read_csv(data_dir / "AAA.csv", parse_dates=["Date"])}
    benchmark_df = pd.read_csv(data_dir / "SPY.csv", parse_dates=["Date"])

    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=data_dir,
        benchmark_dir=data_dir,
        output_dir=tmp_path,
        ticker_categories_file=categories,
        min_history_days=20,
        trend_window=20,
        stale_after_days=30,
        historical_score_replay=HistoricalScoreReplayConfig(
            enabled=True,
            start_date="2022-03-01",
            end_date="2022-06-30",
            frequency="M",
            horizons=(5,),
            top_n_values=(1,),
            cost_bps_values=(0,),
        ),
        manual_dry_run_design=ManualDryRunDesignConfig(enabled=True),
        data_expansion_review=DataExpansionReviewConfig(enabled=True),
        historical_membership_curation=HistoricalMembershipCurationConfig(enabled=True),
        historical_membership_work_queue=HistoricalMembershipWorkQueueConfig(enabled=True),
        historical_membership_batch=HistoricalMembershipBatchConfig(
            enabled=True,
            staging_template_file=str(tmp_path / "historical_membership.staging.batch1.template.csv"),
            source_registry_template_file=str(
                tmp_path / "historical_membership_sources.batch1.template.csv"
            ),
            verification_log_template_file=str(
                tmp_path / "historical_membership_verification_log.batch1.template.csv"
            ),
        ),
    )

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
            "generated_at": "2026-01-01T00:00:00+00:00",
        },
        config,
        market_data,
        benchmark_df,
    )

    assert "historical_replay_scores" in paths
    assert (tmp_path / "historical_replay_scores.csv").exists()
    assert (tmp_path / "historical_score_return_detail.csv").exists()
    assert (tmp_path / "historical_score_return_summary.csv").exists()
    assert (tmp_path / "historical_topn_validation.csv").exists()
    report = json.loads((tmp_path / "historical_score_replay_report.json").read_text(encoding="utf-8"))
    assert report["replay_date_count"] >= 1
    assert "interpretation_guardrails" in report
    assert (tmp_path / "manual_dry_run_plan.json").exists()
    assert (tmp_path / "manual_dry_run_candidate_snapshot.csv").exists()
    assert (tmp_path / "manual_dry_run_gate_status.csv").exists()
    assert (tmp_path / "manual_dry_run_observation_template.csv").exists()
    assert (tmp_path / "manual_dry_run_readiness_report.json").exists()
    assert (tmp_path / "sector_mapping_expansion_report.json").exists()
    assert (tmp_path / "pit_data_requirements_report.json").exists()
    assert (tmp_path / "sector_mapping_quality_report.json").exists()
    assert (tmp_path / "historical_membership_quality_report.json").exists()
    assert (tmp_path / "pit_membership_gap_report.csv").exists()
    assert (tmp_path / "data_readiness_gate_report.json").exists()
    assert (tmp_path / "pit_coverage_by_replay_date.csv").exists()
    assert (tmp_path / "pit_ticker_membership_coverage.csv").exists()
    assert (tmp_path / "pit_membership_validation_issues.csv").exists()
    assert (tmp_path / "pit_readiness_report.json").exists()
    pit_readiness = json.loads((tmp_path / "pit_readiness_report.json").read_text(encoding="utf-8"))
    assert pit_readiness["pit_gate_status"] == "BLOCKED"
    assert pit_readiness["readiness_verdict"] in {
        "PIT_DATASET_MISSING",
        "PIT_DATASET_SYNTHETIC_ONLY",
    }
    assert (tmp_path / "historical_membership_curation_report.json").exists()
    assert (tmp_path / "historical_membership_staging_issues.csv").exists()
    assert (tmp_path / "historical_membership_source_audit.csv").exists()
    curation = json.loads((tmp_path / "historical_membership_curation_report.json").read_text(encoding="utf-8"))
    assert curation["staging_status"] == "NO_STAGING_DATA"
    assert curation["production_promotion_gate"] == "BLOCKED"
    assert curation["production_file_should_be_created"] is False
    assert (tmp_path / "historical_membership_collection_queue.csv").exists()
    assert (tmp_path / "historical_membership_source_review_queue.csv").exists()
    assert (tmp_path / "historical_membership_staging_validation_summary.csv").exists()
    assert (tmp_path / "historical_membership_work_queue_report.json").exists()
    work_queue = json.loads((tmp_path / "historical_membership_work_queue_report.json").read_text(encoding="utf-8"))
    assert work_queue["overall_status"] in {
        "COLLECTION_WORK_QUEUE_READY",
        "NO_REPLAY_DATES_AVAILABLE",
    }
    assert work_queue["pit_gate_status"] == "BLOCKED"
    assert (tmp_path / "historical_membership_batch1_plan.json").exists()
    assert (tmp_path / "historical_membership_batch1_required_records.csv").exists()
    assert (tmp_path / "historical_membership_batch1_verification_checklist.csv").exists()
    batch_plan = json.loads((tmp_path / "historical_membership_batch1_plan.json").read_text(encoding="utf-8"))
    assert batch_plan["batch_status"] in {"READY_FOR_MANUAL_COLLECTION", "COLLECTION_QUEUE_MISSING"}
    assert batch_plan["promotion_policy"]["batch_template_creates_production_dataset"] is False


def test_export_outputs_writes_kap_event_research_outputs_when_enabled(tmp_path: Path) -> None:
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
    market_dir = tmp_path / "bist"
    market_dir.mkdir()
    dates = pd.bdate_range("2026-01-01", periods=10)
    pd.DataFrame(
        {"Date": [date.date().isoformat() for date in dates], "Close": list(range(100, 110))}
    ).to_csv(market_dir / "THYAO.csv", index=False)
    pd.DataFrame(
        {"Date": [date.date().isoformat() for date in dates], "Close": list(range(200, 210))}
    ).to_csv(market_dir / "XU100.csv", index=False)
    events_path = tmp_path / "kap_events.manual.csv"
    events_path.write_text(
        "ticker,event_date,event_type,title,summary,source_url\n"
        "THYAO,2026-01-02,material_disclosure,Yeni is iliskisi,Sirket yeni sozlesme acikladi.,https://kap.org.tr/fixture\n",
        encoding="utf-8",
    )
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=Path("."),
        benchmark_dir=Path("."),
        output_dir=tmp_path,
        ticker_categories_file=categories,
        kap_event_research=KapEventResearchConfig(
            enabled=True,
            manual_events_file=str(events_path),
            market_data_dir=str(market_dir),
            benchmark_file=str(market_dir / "XU100.csv"),
            horizons=(1,),
            require_explicit_provenance=False,
        ),
    )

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
            "generated_at": "2026-01-01T00:00:00+00:00",
        },
        config,
    )

    assert "kap_events_normalized" in paths
    assert "kap_event_labels" in paths
    assert "kap_event_study" in paths
    assert "kap_event_type_summary" in paths
    assert "kap_event_decision_gate" in paths
    gate = json.loads((tmp_path / "kap_event_decision_gate.json").read_text(encoding="utf-8"))
    assert gate["research_scope"] == "READ_ONLY_EVENT_RESEARCH"
    assert gate["paper_live_usage"] == "BLOCKED"
