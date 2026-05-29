from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dashboard.loaders import (
    FORBIDDEN_LANGUAGE,
    MISSING_OUTPUT_MESSAGE,
    DashboardConfig,
    expected_output_paths,
    find_forbidden_language,
    load_dashboard_data,
    validate_output_files,
)
from dashboard.views.data_quality import missing_factor_table, readable_missing_factors
from dashboard.views.label_changes import format_label_changes_table, prepare_ticker_label_changes
from dashboard.views.model_metadata import factor_weights_table, label_rules_table
from dashboard.views.score_history import format_history_table, prepare_ticker_history
from dashboard.views.scores_table import format_scores_table
from dashboard.ui_labels import display_label
from dashboard.views.summary import LABEL_ORDER, label_distribution, label_distribution_chart_data
from dashboard.views.ticker_detail import factor_contribution_table, score_breakdown_series


def test_load_dashboard_data_reads_fixture_outputs(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert list(result.data.scores["ticker"]) == ["AAA", "BBB"]
    assert result.data.explanations["items"][0]["ticker"] == "AAA"
    assert result.data.benchmark_context["benchmark"] == "SPY"
    assert result.data.data_quality["ticker_count"] == 2
    assert result.data.model_metadata["model_version"] == "fixture_v1"
    assert result.data.score_history is not None
    assert list(result.data.score_history["ticker"]) == ["AAA"]
    assert result.data.label_changes is not None
    assert list(result.data.label_changes["ticker"]) == ["AAA"]


def test_validate_output_files_reports_missing_files(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path, omit={"benchmark_context"})

    ok, missing = validate_output_files(tmp_path)
    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert ok is False
    assert expected_output_paths(tmp_path)["benchmark_context"] in missing
    assert result.ok is False
    assert MISSING_OUTPUT_MESSAGE in result.message


def test_missing_model_metadata_reports_clear_loader_message(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path, omit={"model_metadata"})

    ok, missing = validate_output_files(tmp_path)
    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert ok is False
    assert expected_output_paths(tmp_path)["model_metadata"] in missing
    assert result.ok is False
    assert MISSING_OUTPUT_MESSAGE in result.message


def test_missing_score_history_is_optional(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path, omit={"score_history"})

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.score_history is None


def test_missing_forward_shadow_files_are_optional(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path, omit={"forward_shadow_registry", "forward_shadow_outcomes"})

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.forward_shadow_registry is None
    assert result.data.forward_shadow_outcomes is None


def test_missing_label_forward_summary_is_optional(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.label_forward_summary is None


def test_missing_fundamental_files_are_optional(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.fundamental_snapshot is None
    assert result.data.fundamental_coverage is None


def test_load_dashboard_data_reads_fundamental_files_when_present(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)
    snapshot = pd.DataFrame(
        {
            "run_date": ["2026-05-29"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": ["AAA"],
            "has_fundamental_data": [True],
            "fundamental_data_status": ["AVAILABLE"],
            "as_of_date": ["2026-05-01"],
            "source": ["fixture_test"],
            "market_cap": [1000000000],
            "pe_ratio": [18.5],
            "forward_pe": [17.2],
            "price_to_sales": [4.1],
            "price_to_book": [3.2],
            "revenue_growth": [0.12],
            "eps_growth": [0.08],
            "gross_margin": [0.55],
            "operating_margin": [0.22],
            "free_cash_flow_yield": [0.04],
            "debt_to_equity": [0.35],
            "roe": [0.15],
            "missing_fundamental_fields": [""],
        }
    )
    coverage = {
        "run_date": "2026-05-29",
        "universe": "fixture",
        "universe_display_name": "Fixture Universe",
        "benchmark": "SPY",
        "input_file": "data/fundamentals.csv",
        "input_status": "LOADED",
        "ticker_count": 1,
        "available_count": 1,
        "partial_count": 0,
        "missing_count": 0,
        "coverage_rate": 1.0,
        "missing_tickers": [],
        "missing_field_counts": {},
        "data_sources": ["fixture_test"],
        "limitations": ["read-only enrichment"],
    }
    snapshot.to_csv(tmp_path / "fundamental_snapshot.csv", index=False)
    (tmp_path / "fundamental_coverage_report.json").write_text(json.dumps(coverage), encoding="utf-8")

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.fundamental_snapshot is not None
    assert result.data.fundamental_coverage is not None
    assert result.data.fundamental_coverage["input_status"] == "LOADED"


def test_missing_universe_snapshot_files_are_optional(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.universe_snapshot is None
    assert result.data.point_in_time_report is None


def test_load_dashboard_data_reads_universe_snapshot_files_when_present(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)
    snapshot = {
        "universe": "fixture",
        "universe_display_name": "Fixture Universe",
        "ticker_count": 2,
        "point_in_time_mode": "local_snapshot",
        "point_in_time_status": "LOCAL_SNAPSHOT_ONLY",
        "survivorship_risk_status": "NOT_CONTROLLED",
        "benchmark_available": True,
        "limitations": ["Local static snapshot."],
    }
    report = {
        "universe": "fixture",
        "point_in_time_status": "LOCAL_SNAPSHOT_ONLY",
        "survivorship_risk_status": "NOT_CONTROLLED",
        "market_data_available_count": 2,
        "market_data_missing_count": 0,
        "warnings": [],
        "limitations": ["Local static snapshot."],
        "recommended_next_steps": ["Add historical membership dataset."],
    }
    (tmp_path / "universe_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    (tmp_path / "point_in_time_report.json").write_text(json.dumps(report), encoding="utf-8")

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.universe_snapshot is not None
    assert result.data.point_in_time_report is not None
    assert result.data.universe_snapshot["point_in_time_status"] == "LOCAL_SNAPSHOT_ONLY"


def test_load_dashboard_data_reads_label_forward_summary_when_present(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)
    summary = pd.DataFrame(
        {
            "generated_at": ["2026-05-29T00:00:00+00:00"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "model_version": ["fixture_v1"],
            "label_at_run": ["Candidate"],
            "horizon_days": [5],
            "total_observations": [1],
            "completed_count": [0],
            "pending_count": [1],
            "missing_data_count": [0],
            "insufficient_data_count": [0],
            "average_forward_return": [pd.NA],
            "median_forward_return": [pd.NA],
            "average_benchmark_forward_return": [pd.NA],
            "median_benchmark_forward_return": [pd.NA],
            "average_excess_forward_return": [pd.NA],
            "median_excess_forward_return": [pd.NA],
            "positive_forward_observation_rate": [pd.NA],
            "positive_excess_observation_rate": [pd.NA],
            "sample_note": ["NO_COMPLETED_OBSERVATIONS_YET"],
        }
    )
    summary.to_csv(tmp_path / "label_forward_summary.csv", index=False)

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.label_forward_summary is not None
    assert result.data.label_forward_summary.iloc[0]["sample_note"] == "NO_COMPLETED_OBSERVATIONS_YET"


def test_load_dashboard_data_reads_forward_shadow_when_present(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)
    registry = pd.DataFrame(
        {
            "run_date": ["2026-05-29"],
            "generated_at": ["2026-05-29T00:00:00+00:00"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": ["AAA"],
            "label": ["Candidate"],
            "rank": [1],
            "final_score": [80.0],
            "model_version": ["fixture_v1"],
            "data_quality_status": ["OK"],
            "warning_count": [0],
            "tracking_status": ["TRACKING"],
            "read_only_scope": ["NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE"],
        }
    )
    outcomes = pd.DataFrame(
        {
            "run_date": ["2026-05-29"],
            "outcome_generated_at": ["2026-05-29T00:00:00+00:00"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": ["AAA"],
            "label_at_run": ["Candidate"],
            "rank_at_run": [1],
            "score_at_run": [80.0],
            "model_version": ["fixture_v1"],
            "horizon_days": [5],
            "entry_date": ["2026-05-29"],
            "outcome_date": [pd.NA],
            "entry_close": [100.0],
            "outcome_close": [pd.NA],
            "benchmark_entry_close": [200.0],
            "benchmark_outcome_close": [pd.NA],
            "forward_return": [pd.NA],
            "benchmark_forward_return": [pd.NA],
            "excess_forward_return": [pd.NA],
            "outcome_status": ["PENDING"],
        }
    )
    registry.to_csv(tmp_path / "forward_shadow_registry.csv", index=False)
    outcomes.to_csv(tmp_path / "forward_shadow_outcomes.csv", index=False)

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.forward_shadow_registry is not None
    assert result.data.forward_shadow_outcomes is not None


def test_missing_sector_breakdown_is_optional(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path, omit={"sector_breakdown"})

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.sector_breakdown is None


def test_load_dashboard_data_reads_sector_breakdown_when_present(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path)
    sector = pd.DataFrame(
        {
            "run_date": ["2026-05-29"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "sector": ["Tech"],
            "ticker_count": [2],
            "scored_ticker_count": [2],
            "candidate_count": [1],
            "watchlist_count": [1],
            "avoid_count": [0],
            "insufficient_data_count": [0],
            "average_final_score": [62.5],
            "median_final_score": [62.5],
            "average_relative_momentum_score": [70.0],
            "average_trend_quality_score": [65.0],
            "average_risk_volatility_score": [55.0],
            "average_liquidity_score": [87.5],
            "warning_count_total": [0],
            "data_quality_warning_count": [0],
            "top_tickers_by_score": ["AAA (80.00); BBB (45.00)"],
        }
    )
    sector.to_csv(tmp_path / "sector_breakdown.csv", index=False)

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.sector_breakdown is not None
    assert list(result.data.sector_breakdown["sector"]) == ["Tech"]


def test_missing_label_changes_is_optional(tmp_path: Path) -> None:
    _write_fixture_outputs(tmp_path, omit={"label_changes"})

    result = load_dashboard_data(DashboardConfig(output_dir=tmp_path))

    assert result.ok is True
    assert result.data is not None
    assert result.data.label_changes is None


def test_expected_output_paths_names_four_inputs(tmp_path: Path) -> None:
    paths = expected_output_paths(tmp_path)

    assert {path.name for path in paths.values()} == {
        "stock_scores_latest.csv",
        "stock_score_explanations_latest.json",
        "benchmark_context.json",
        "data_quality_report.json",
        "model_metadata.json",
    }


def test_forbidden_language_guard_detects_terms() -> None:
    assert find_forbidden_language("Candidate classification only.") == []
    found = find_forbidden_language("This text says buy, sell, and recommendation.")

    assert found == FORBIDDEN_LANGUAGE


def test_label_distribution_uses_product_order() -> None:
    scores = pd.DataFrame({"label": ["Watchlist", "Candidate", "Avoid", "Watchlist"]})

    counts = label_distribution(scores)
    chart_data = label_distribution_chart_data(scores)

    assert list(counts.index) == LABEL_ORDER
    assert list(counts.values) == [1, 2, 1, 0]
    assert list(chart_data["Label"]) == [display_label(label) for label in LABEL_ORDER]
    assert list(chart_data["Order"]) == [0, 1, 2, 3]


def test_scores_table_uses_friendly_columns_and_rounding() -> None:
    scores = pd.DataFrame(
        {
            "rank": [1.0],
            "ticker": ["AAA"],
            "label": ["Candidate"],
            "final_score": [80.12345],
            "relative_momentum_score": [90.987],
            "trend_quality_score": [85.555],
            "risk_volatility_score": [70.444],
            "liquidity_score": [95.333],
            "pullback_extension_score": [55.222],
            "warning_count": [0],
            "data_quality_status": ["OK"],
        }
    )

    table = format_scores_table(scores)

    assert "Final Skor" in table.columns
    assert "Göreli Momentum" in table.columns
    assert "Risk / Volatilite" in table.columns
    assert "relative_momentum_score" not in table.columns
    assert "risk_volatility_score" not in table.columns
    assert table.loc[0, "Final Skor"] == 80.12
    assert table.loc[0, "Göreli Momentum"] == 90.99
    assert str(table.loc[0, "Sıra"]) == "1"


def test_detail_helpers_return_readable_tables() -> None:
    record = pd.Series(
        {
            "relative_momentum_score": 90.987,
            "trend_quality_score": 85.555,
            "risk_volatility_score": 70.444,
            "liquidity_score": 95.333,
            "pullback_extension_score": 55.222,
        }
    )

    breakdown = score_breakdown_series(record)
    contributions = factor_contribution_table({"relative_momentum_score": 27.1234})

    assert "Göreli Momentum" in breakdown.index
    assert breakdown["Göreli Momentum"] == 90.99
    assert list(contributions.columns) == ["Faktör", "Katkı"]
    assert contributions.loc[0, "Faktör"] == "Göreli Momentum"
    assert contributions.loc[0, "Katkı"] == 27.12


def test_missing_factor_table_is_readable() -> None:
    table = missing_factor_table({"BRK.B": ["relative_momentum_60", "volatility_20"]})

    assert list(table.columns) == ["Ticker", "Eksik Faktörler"]
    assert table.loc[0, "Ticker"] == "BRK.B"
    assert "60G Göreli Momentum" in table.loc[0, "Eksik Faktörler"]
    assert "20G Volatilite" in table.loc[0, "Eksik Faktörler"]


def test_missing_factor_labels_are_human_readable() -> None:
    labels = readable_missing_factors(
        [
            "relative_momentum_60",
            "relative_momentum_20",
            "volatility_20",
            "avg_volume_20",
            "distance_trend_ma",
            "pullback_5",
        ]
    )

    assert labels == [
        "60G Göreli Momentum",
        "20G Göreli Momentum",
        "20G Volatilite",
        "20G Ortalama Hacim",
        "Trend MA Uzaklığı",
        "5G Geri Çekilme",
    ]


def test_model_metadata_helpers_create_readable_tables() -> None:
    metadata = {
        "factor_groups": ["relative_momentum_score"],
        "scoring_weights": {"relative_momentum_score": 0.3},
        "factor_group_descriptions": {"relative_momentum_score": "Relative context."},
        "label_rules": {"Candidate": "Top classification."},
    }

    factors = factor_weights_table(metadata)
    rules = label_rules_table(metadata)

    assert list(factors.columns) == ["Faktör Grubu", "Ağırlık", "Açıklama"]
    assert factors.loc[0, "Faktör Grubu"] == "Göreli Momentum"
    assert factors.loc[0, "Ağırlık"] == 0.3
    assert list(rules.columns) == ["Etiket", "Kural"]


def test_score_history_helpers_filter_and_format_selected_ticker() -> None:
    history = pd.DataFrame(
        {
            "run_date": ["2026-05-28", "2026-05-29"],
            "generated_at": ["2026-05-28T00:00:00+00:00", "2026-05-29T00:00:00+00:00"],
            "ticker": ["AAA", "BBB"],
            "rank": [1, 2],
            "final_score": [80.1234, 40.0],
            "label": ["Candidate", "Watchlist"],
            "warning_count": [0, 1],
            "data_quality_status": ["OK", "OK"],
            "model_version": ["v1", "v1"],
        }
    )

    selected = prepare_ticker_history(history, "AAA")
    table = format_history_table(selected)

    assert len(selected) == 1
    assert table.loc[0, "Ticker"] == "AAA"
    assert table.loc[0, "Final Skor"] == 80.12


def test_label_change_helpers_filter_and_format_selected_ticker() -> None:
    changes = pd.DataFrame(
        {
            "change_date": ["2026-05-29"],
            "ticker": ["AAA"],
            "previous_label": ["Watchlist"],
            "current_label": ["Candidate"],
            "previous_score": [70.0],
            "current_score": [80.1234],
            "score_delta": [10.1234],
            "previous_rank": [3],
            "current_rank": [1],
            "rank_delta": [-2],
            "change_type": ["ENTERED_CANDIDATE"],
        }
    )

    selected = prepare_ticker_label_changes(changes, "AAA")
    table = format_label_changes_table(selected)

    assert len(selected) == 1
    assert table.loc[0, "Ticker"] == "AAA"
    assert table.loc[0, "Güncel Skor"] == 80.12
    assert table.loc[0, "Değişim Türü"] == "ENTERED_CANDIDATE"


def _write_fixture_outputs(output_dir: Path, omit: set[str] | None = None) -> None:
    omit = omit or set()
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(
        {
            "run_date": ["2026-05-29", "2026-05-29"],
            "universe": ["fixture", "fixture"],
            "universe_display_name": ["Fixture Universe", "Fixture Universe"],
            "universe_note": ["Fixture subset.", "Fixture subset."],
            "benchmark": ["SPY", "SPY"],
            "ticker": ["AAA", "BBB"],
            "final_score": [80.0, 45.0],
            "rank": [1, 2],
            "label": ["Candidate", "Watchlist"],
            "relative_momentum_score": [90.0, 50.0],
            "trend_quality_score": [85.0, 45.0],
            "risk_volatility_score": [70.0, 40.0],
            "liquidity_score": [95.0, 80.0],
            "pullback_extension_score": [55.0, 50.0],
            "benchmark_context_flag": ["BENCHMARK_CONTEXT_NORMAL", "BENCHMARK_CONTEXT_NORMAL"],
            "data_quality_status": ["OK", "OK"],
            "warning_count": [0, 0],
        }
    )
    explanations = {
        "run_date": "2026-05-29",
        "universe": "fixture",
        "universe_display_name": "Fixture Universe",
        "universe_note": "Fixture subset.",
        "benchmark": "SPY",
        "read_only_scope": "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE",
        "items": [
            {
                "ticker": "AAA",
                "label": "Candidate",
                "final_score": 80.0,
                "factor_contributions": {"relative_momentum_score": 27.0},
                "top_positive_drivers": ["relative_momentum_score"],
                "top_negative_drivers": ["pullback_extension_score"],
                "human_readable_reason": "Relative momentum is strong versus benchmark.",
                "data_warnings": [],
                "benchmark_context": {"benchmark": "SPY"},
                "label_reason": "Top-ranked cross-sectional profile.",
                "model_limitations": ["Read-only research classification."],
            }
        ],
    }
    benchmark = {
        "benchmark": "SPY",
        "latest_date": "2026-05-29",
        "momentum_20": 0.03,
        "momentum_60": 0.08,
        "realized_volatility_20": 0.01,
        "context_flags": ["BENCHMARK_CONTEXT_NORMAL"],
        "context_flag_descriptions": {
            "BENCHMARK_CONTEXT_NORMAL": "Benchmark context does not trigger a caution flag."
        },
        "data_freshness_status": "FRESH",
    }
    quality = {
        "universe": "fixture",
        "universe_display_name": "Fixture Universe",
        "universe_note": "Fixture subset.",
        "ticker_count": 2,
        "scored_ticker_count": 2,
        "insufficient_data_count": 0,
        "stale_ticker_count": 0,
        "insufficient_tickers": [],
        "stale_tickers": [],
        "missing_factor_by_ticker": {},
        "integrity_summary": {"status": "OK"},
    }
    metadata = {
        "model_name": "fixture_model",
        "model_version": "fixture_v1",
        "run_date": "2026-05-29",
        "generated_at": "2026-05-29T00:00:00+00:00",
        "universe": "fixture",
        "universe_display_name": "Fixture Universe",
        "universe_note": "Fixture subset.",
        "benchmark": "SPY",
        "output_dir": str(output_dir),
        "read_only_scope": "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE",
        "factor_groups": ["relative_momentum_score"],
        "factor_group_descriptions": {"relative_momentum_score": "Relative context."},
        "scoring_weights": {"relative_momentum_score": 0.3},
        "label_rules": {"Candidate": "Top classification."},
        "thresholds": {"candidate_threshold": 70.0},
        "normalization_method": "Cross-sectional percentile rank.",
        "data_requirements": {"input_columns": ["Date", "Open", "High", "Low", "Close", "Volume"]},
        "model_limitations": ["Read-only classification model."],
        "forbidden_actions": ["no orders", "no broker"],
    }
    history = pd.DataFrame(
        {
            "run_date": ["2026-05-29"],
            "generated_at": ["2026-05-29T00:00:00+00:00"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": ["AAA"],
            "rank": [1],
            "final_score": [80.0],
            "label": ["Candidate"],
            "relative_momentum_score": [90.0],
            "trend_quality_score": [85.0],
            "risk_volatility_score": [70.0],
            "liquidity_score": [95.0],
            "pullback_extension_score": [55.0],
            "warning_count": [0],
            "data_quality_status": ["OK"],
            "model_version": ["fixture_v1"],
        }
    )
    changes = pd.DataFrame(
        {
            "change_date": ["2026-05-29"],
            "generated_at": ["2026-05-29T00:00:00+00:00"],
            "universe": ["fixture"],
            "universe_display_name": ["Fixture Universe"],
            "benchmark": ["SPY"],
            "ticker": ["AAA"],
            "previous_run_date": ["2026-05-28"],
            "current_run_date": ["2026-05-29"],
            "previous_label": ["Watchlist"],
            "current_label": ["Candidate"],
            "previous_score": [70.0],
            "current_score": [80.0],
            "score_delta": [10.0],
            "previous_rank": [3],
            "current_rank": [1],
            "rank_delta": [-2],
            "model_version": ["fixture_v1"],
            "change_type": ["ENTERED_CANDIDATE"],
        }
    )

    if "scores" not in omit:
        scores.to_csv(output_dir / "stock_scores_latest.csv", index=False)
    if "explanations" not in omit:
        (output_dir / "stock_score_explanations_latest.json").write_text(
            json.dumps(explanations), encoding="utf-8"
        )
    if "benchmark_context" not in omit:
        (output_dir / "benchmark_context.json").write_text(json.dumps(benchmark), encoding="utf-8")
    if "data_quality" not in omit:
        (output_dir / "data_quality_report.json").write_text(json.dumps(quality), encoding="utf-8")
    if "model_metadata" not in omit:
        (output_dir / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if "score_history" not in omit:
        history.to_csv(output_dir / "score_history.csv", index=False)
    if "label_changes" not in omit:
        changes.to_csv(output_dir / "label_changes.csv", index=False)
