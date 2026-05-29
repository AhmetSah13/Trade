from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import ScoreDiagnosticsConfig, ScoringConfig
from src.stock_scoring.score_diagnostics import (
    FACTOR_NAMES,
    FACTOR_RETURN_COLUMNS,
    HORIZON_DIAGNOSTIC_COLUMNS,
    LABEL_FAILURE_COLUMNS,
    build_factor_return_diagnostics,
    build_horizon_diagnostics,
    build_label_failure_diagnostics,
    build_merged_diagnostics_frame,
    run_score_diagnostics,
    update_score_diagnostics,
)
from src.stock_scoring.score_return_validation import FORBIDDEN_LANGUAGE, VALIDATION_COMPLETED

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _replay_scores() -> pd.DataFrame:
    rows = []
    for index in range(10):
        score = 95.0 - index * 8.0
        rows.append(
            {
                "replay_date": "2022-06-30",
                "ticker": f"T{index:02d}",
                "final_score": score,
                "rank": index + 1,
                "label": "Candidate" if index < 2 else ("Avoid" if index >= 8 else "Watchlist"),
                "relative_momentum_score": score,
                "trend_quality_score": score - 2,
                "risk_volatility_score": score - 4,
                "liquidity_score": score - 1,
                "pullback_extension_score": score - 3,
            }
        )
    return pd.DataFrame(rows)


def _detail() -> pd.DataFrame:
    rows = []
    for index in range(10):
        score = 95.0 - index * 8.0
        excess = 0.12 - index * 0.025
        rows.append(
            {
                "run_date": "2022-06-30",
                "universe": "fixture",
                "benchmark": "SPY",
                "ticker": f"T{index:02d}",
                "rank": index + 1,
                "final_score": score,
                "label": "Candidate" if index < 2 else ("Avoid" if index >= 8 else "Watchlist"),
                "horizon_days": 5,
                "forward_return": excess + 0.01,
                "benchmark_forward_return": 0.01,
                "excess_forward_return": excess,
                "validation_status": VALIDATION_COMPLETED,
            }
        )
    return pd.DataFrame(rows)


def _topn() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_date": ["2022-06-30", "2022-06-30"],
            "horizon_days": [5, 5],
            "top_n": [2, 1],
            "cost_bps": [0, 0],
            "basket_excess_forward_return": [0.075, 0.10],
            "validation_status": [VALIDATION_COMPLETED, VALIDATION_COMPLETED],
        }
    )


def test_factor_correlations_are_correct() -> None:
    merged = build_merged_diagnostics_frame(_replay_scores(), _detail())
    factor_df = build_factor_return_diagnostics(merged)
    final_row = factor_df[(factor_df["factor_name"] == "final_score") & (factor_df["horizon_days"] == 5)].iloc[0]
    assert final_row["pearson_excess_return"] == pytest.approx(1.0, abs=1e-9)
    assert final_row["spearman_excess_return"] == pytest.approx(1.0, abs=1e-9)


def test_top_quintile_minus_bottom_quintile_spread_is_correct() -> None:
    merged = build_merged_diagnostics_frame(_replay_scores(), _detail())
    factor_df = build_factor_return_diagnostics(merged)
    final_row = factor_df[(factor_df["factor_name"] == "final_score") & (factor_df["horizon_days"] == 5)].iloc[0]
    assert final_row["top_quintile_avg_excess"] > final_row["bottom_quintile_avg_excess"]
    assert final_row["top_minus_bottom_excess"] == pytest.approx(
        final_row["top_quintile_avg_excess"] - final_row["bottom_quintile_avg_excess"]
    )


def test_label_diagnostic_aggregation_is_correct() -> None:
    merged = build_merged_diagnostics_frame(_replay_scores(), _detail())
    label_df = build_label_failure_diagnostics(merged)
    candidate = label_df[(label_df["label"] == "Candidate") & (label_df["horizon_days"] == 5)].iloc[0]
    avoid = label_df[(label_df["label"] == "Avoid") & (label_df["horizon_days"] == 5)].iloc[0]
    assert candidate["average_excess_forward_return"] > avoid["average_excess_forward_return"]
    assert candidate["average_relative_momentum_score"] > avoid["average_relative_momentum_score"]


def test_horizon_diagnostic_grouping_is_correct() -> None:
    merged = build_merged_diagnostics_frame(_replay_scores(), _detail())
    factor_df = build_factor_return_diagnostics(merged)
    horizon_df = build_horizon_diagnostics(merged, factor_df, _topn())
    row = horizon_df.iloc[0]
    assert row["horizon_days"] == 5
    assert row["topn_best_group"] == "Top-1"
    assert row["topn_average_excess"] == pytest.approx(0.10)
    assert row["factor_best_signal"] in FACTOR_NAMES


def test_empty_input_produces_deterministic_empty_report(tmp_path: Path) -> None:
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path,
        score_diagnostics=ScoreDiagnosticsConfig(enabled=True),
    )
    paths = update_score_diagnostics(config, "2026-01-01T00:00:00+00:00")
    report = json.loads(paths["score_diagnostics_report"].read_text(encoding="utf-8"))
    assert report["status"] == "SUCCESS"
    assert pd.read_csv(paths["factor_return_diagnostics"]).empty
    assert pd.read_csv(paths["label_failure_diagnostics"]).empty
    assert pd.read_csv(paths["horizon_diagnostics"]).empty
    assert "do_not_change_yet" in report


def test_forbidden_language_not_in_report() -> None:
    results = run_score_diagnostics(replay_scores_df=_replay_scores(), detail_df=_detail(), topn_df=_topn())
    report = results["score_diagnostics_report"]
    text_parts = [
        *(str(item) for item in report.get("key_findings", [])),
        *(str(item) for item in report.get("label_failure_findings", [])),
        str(report.get("horizon_recommendation", "")),
        *(str(item) for item in report.get("model_change_recommendations", [])),
        *(str(item) for item in report.get("do_not_change_yet", [])),
        *(str(item) for item in report.get("limitations", [])),
    ]
    report_text = " ".join(text_parts).lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            continue
        assert token not in report_text


def test_required_columns_exist() -> None:
    results = run_score_diagnostics(replay_scores_df=_replay_scores(), detail_df=_detail(), topn_df=_topn())
    assert list(results["factor_return_diagnostics"].columns) == FACTOR_RETURN_COLUMNS
    assert list(results["label_failure_diagnostics"].columns) == LABEL_FAILURE_COLUMNS
    assert list(results["horizon_diagnostics"].columns) == HORIZON_DIAGNOSTIC_COLUMNS
    report = results["score_diagnostics_report"]
    assert "model_change_recommendations" in report
    assert "limitations" in report


def test_model_scoring_files_are_unchanged_after_diagnostics_run(tmp_path: Path) -> None:
    before = _hashes(PROTECTED_SCORING_FILES)
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path,
        score_diagnostics=ScoreDiagnosticsConfig(enabled=True),
    )
    replay_scores = _replay_scores()
    detail = _detail()
    replay_scores.to_csv(tmp_path / "historical_replay_scores.csv", index=False)
    detail.to_csv(tmp_path / "historical_score_return_detail.csv", index=False)
    _topn().to_csv(tmp_path / "historical_topn_validation.csv", index=False)
    update_score_diagnostics(config, "2026-01-01T00:00:00+00:00")
    after = _hashes(PROTECTED_SCORING_FILES)
    assert before == after
