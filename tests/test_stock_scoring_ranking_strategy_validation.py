from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import RankingStrategyValidationConfig, ScoringConfig
from src.stock_scoring.ranking_strategy_validation import (
    DETAIL_COLUMNS,
    SUMMARY_COLUMNS,
    TOPN_COLUMNS,
    build_ranking_strategy_detail,
    build_ranking_strategy_summary,
    build_ranking_strategy_topn,
    compute_ranking_score,
    run_ranking_strategy_validation,
    update_ranking_strategy_validation,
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


def _row(
    *,
    ticker: str,
    score: float,
    momentum: float,
    trend: float,
    risk: float,
    liquidity: float,
    pullback: float,
    excess: float,
    rank: int,
) -> tuple[dict[str, object], dict[str, object]]:
    replay = {
        "replay_date": "2022-06-30",
        "ticker": ticker,
        "final_score": score,
        "rank": rank,
        "label": "Watchlist",
        "relative_momentum_score": momentum,
        "trend_quality_score": trend,
        "risk_volatility_score": risk,
        "liquidity_score": liquidity,
        "pullback_extension_score": pullback,
    }
    detail = {
        "run_date": "2022-06-30",
        "universe": "fixture",
        "benchmark": "SPY",
        "ticker": ticker,
        "rank": rank,
        "final_score": score,
        "label": "Watchlist",
        "horizon_days": 5,
        "forward_return": excess + 0.01,
        "benchmark_forward_return": 0.01,
        "excess_forward_return": excess,
        "validation_status": VALIDATION_COMPLETED,
    }
    return replay, detail


def _fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
    replay_rows = []
    detail_rows = []
    specs = [
        ("AAA", 90.0, 95.0, 90.0, 80.0, 85.0, 70.0, 0.10, 1),
        ("BBB", 80.0, 85.0, 80.0, 70.0, 75.0, 60.0, 0.05, 2),
        ("CCC", 70.0, 75.0, 70.0, 60.0, 65.0, 50.0, 0.02, 3),
        ("DDD", 60.0, 65.0, 60.0, 50.0, 55.0, 40.0, -0.01, 4),
        ("EEE", 50.0, 55.0, 50.0, 40.0, 45.0, 30.0, -0.03, 5),
    ]
    for spec in specs:
        replay, detail = _row(
            ticker=spec[0],
            score=spec[1],
            momentum=spec[2],
            trend=spec[3],
            risk=spec[4],
            liquidity=spec[5],
            pullback=spec[6],
            excess=spec[7],
            rank=spec[8],
        )
        replay_rows.append(replay)
        detail_rows.append(detail)
    return pd.DataFrame(replay_rows), pd.DataFrame(detail_rows)


def test_ranking_score_calculation_is_correct() -> None:
    row = pd.Series(
        {
            "final_score": 80.0,
            "relative_momentum_score": 90.0,
            "trend_quality_score": 70.0,
            "risk_volatility_score": 60.0,
            "liquidity_score": 50.0,
            "pullback_extension_score": 40.0,
        }
    )
    assert compute_ranking_score("production_final_score", row) == 80.0
    assert compute_ranking_score("momentum_trend_equal", row) == pytest.approx(80.0)
    assert compute_ranking_score("momentum_trend_liquidity_equal", row) == pytest.approx(70.0)


def test_momentum_trend_equal_is_correct() -> None:
    row = pd.Series({"relative_momentum_score": 80.0, "trend_quality_score": 60.0})
    assert compute_ranking_score("momentum_trend_equal", row) == pytest.approx(70.0)


def test_momentum_trend_liquidity_equal_is_correct() -> None:
    row = pd.Series(
        {
            "relative_momentum_score": 90.0,
            "trend_quality_score": 60.0,
            "liquidity_score": 30.0,
        }
    )
    assert compute_ranking_score("momentum_trend_liquidity_equal", row) == pytest.approx(60.0)


def test_no_risk_no_pullback_excludes_factors() -> None:
    row = pd.Series(
        {
            "relative_momentum_score": 90.0,
            "trend_quality_score": 60.0,
            "liquidity_score": 30.0,
            "risk_volatility_score": 100.0,
            "pullback_extension_score": 100.0,
        }
    )
    score = compute_ranking_score("no_risk_no_pullback", row)
    expected = (90.0 * 0.30 + 60.0 * 0.25 + 30.0 * 0.15) / 0.70
    assert score == pytest.approx(expected)


def test_topn_selection_is_deterministic() -> None:
    replay, detail = _fixtures()
    result = build_ranking_strategy_detail(replay, detail, "production_final_score", "2026-01-01T00:00:00+00:00", (5,))
    topn = build_ranking_strategy_topn(result, "2026-01-01T00:00:00+00:00", (2,), (0,))
    row = topn.iloc[0]
    assert row["selected_tickers"] == "AAA,BBB"


def test_equal_weight_basket_return_is_correct() -> None:
    replay, detail = _fixtures()
    result = build_ranking_strategy_detail(replay, detail, "production_final_score", "2026-01-01T00:00:00+00:00", (5,))
    topn = build_ranking_strategy_topn(result, "2026-01-01T00:00:00+00:00", (2,), (0,))
    row = topn.iloc[0]
    assert row["basket_excess_forward_return"] == pytest.approx(0.075)


def test_cost_adjusted_return_is_correct() -> None:
    replay, detail = _fixtures()
    result = build_ranking_strategy_detail(replay, detail, "production_final_score", "2026-01-01T00:00:00+00:00", (5,))
    topn = build_ranking_strategy_topn(result, "2026-01-01T00:00:00+00:00", (2,), (0, 25))
    base = topn[topn["cost_bps"] == 0].iloc[0]
    cost = topn[topn["cost_bps"] == 25].iloc[0]
    assert cost["basket_excess_return_after_cost"] == pytest.approx(base["basket_excess_forward_return"] - 0.005)


def test_production_baseline_comparison_is_present() -> None:
    replay, detail = _fixtures()
    config = RankingStrategyValidationConfig(enabled=True, horizons=(5,), top_n_values=(2,), cost_bps_values=(0,))
    results = run_ranking_strategy_validation(
        replay_scores_df=replay,
        detail_df=detail,
        generated_at="2026-01-01T00:00:00+00:00",
        config=config,
    )
    report = results["ranking_strategy_report"]
    assert report["status"] == "SUCCESS"
    assert "production_baseline_comparison" in report
    assert any(item["baseline_model"] == "production_final_score" for item in report["production_baseline_comparison"])


def test_empty_input_produces_deterministic_empty_report() -> None:
    config = RankingStrategyValidationConfig(enabled=True)
    results = run_ranking_strategy_validation(
        replay_scores_df=pd.DataFrame(),
        detail_df=pd.DataFrame(),
        generated_at="2026-01-01T00:00:00+00:00",
        config=config,
    )
    assert results["ranking_strategy_report"]["status"] == "INSUFFICIENT_INPUT"
    assert results["ranking_strategy_validation_detail"].empty


def test_required_columns_exist() -> None:
    replay, detail = _fixtures()
    config = RankingStrategyValidationConfig(enabled=True, horizons=(5,), top_n_values=(2,), cost_bps_values=(0,))
    results = run_ranking_strategy_validation(
        replay_scores_df=replay,
        detail_df=detail,
        generated_at="2026-01-01T00:00:00+00:00",
        config=config,
    )
    assert list(results["ranking_strategy_validation_detail"].columns) == DETAIL_COLUMNS
    assert list(results["ranking_strategy_topn"].columns) == TOPN_COLUMNS
    summary = build_ranking_strategy_summary(results["ranking_strategy_topn"], "2026-01-01T00:00:00+00:00")
    assert list(summary.columns) == SUMMARY_COLUMNS


def test_forbidden_language_not_in_report() -> None:
    replay, detail = _fixtures()
    config = RankingStrategyValidationConfig(enabled=True, horizons=(5,), top_n_values=(2,), cost_bps_values=(0,))
    results = run_ranking_strategy_validation(
        replay_scores_df=replay,
        detail_df=detail,
        generated_at="2026-01-01T00:00:00+00:00",
        config=config,
    )
    report = results["ranking_strategy_report"]
    text_parts = [
        *(str(item) for item in report.get("robustness_notes", [])),
        *(str(item) for item in report.get("weak_findings", [])),
        *(str(item) for item in report.get("promising_findings", [])),
        *(str(item) for item in report.get("model_change_candidates", [])),
        *(str(item) for item in report.get("do_not_change_yet", [])),
        *(str(item) for item in report.get("limitations", [])),
    ]
    report_text = " ".join(text_parts).lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            continue
        assert token not in report_text


def test_model_scoring_files_are_unchanged_after_validation_run(tmp_path: Path) -> None:
    before = _hashes(PROTECTED_SCORING_FILES)
    replay, detail = _fixtures()
    replay.to_csv(tmp_path / "historical_replay_scores.csv", index=False)
    detail.to_csv(tmp_path / "historical_score_return_detail.csv", index=False)
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path,
        ranking_strategy_validation=RankingStrategyValidationConfig(enabled=True, horizons=(5,), top_n_values=(2,)),
    )
    update_ranking_strategy_validation(config, "2026-01-01T00:00:00+00:00")
    after = _hashes(PROTECTED_SCORING_FILES)
    assert before == after
    report = json.loads((tmp_path / "ranking_strategy_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "SUCCESS"
