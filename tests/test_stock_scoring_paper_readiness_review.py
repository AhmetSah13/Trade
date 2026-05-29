from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import PaperReadinessReviewConfig, ScoringConfig
from src.stock_scoring.paper_readiness_review import (
    GATE_COLUMNS,
    STRESS_COLUMNS,
    SUMMARY_COLUMNS,
    build_paper_readiness_gate,
    build_paper_readiness_summary,
    classify_readiness_status,
    run_paper_readiness_review,
    update_paper_readiness_review,
)
from src.stock_scoring.score_return_validation import FORBIDDEN_LANGUAGE

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]

GENERATED_AT = "2026-01-01T00:00:00+00:00"
REVIEW_CONFIG = PaperReadinessReviewConfig(enabled=True)


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _risk_summary_row(
    *,
    model: str,
    rule: str,
    total: float,
    excess: float,
    dd: float,
    rdd: float,
    turnover: float = 0.55,
    exposure: float = 0.85,
) -> dict[str, object]:
    return {
        "generated_at": GENERATED_AT,
        "ranking_model": model,
        "risk_control_rule": rule,
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
        "total_return": total,
        "excess_total_return": excess,
        "max_drawdown": dd,
        "return_to_drawdown_ratio": rdd,
        "positive_period_rate": 0.7,
        "average_turnover": turnover,
        "average_exposure": exposure,
        "completed_rebalance_count": 49,
    }


def _oos_row(*, model: str, completed: int, excess: float) -> dict[str, object]:
    return {
        "ranking_model": model,
        "split_name": "out_of_sample",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
        "completed_basket_count": completed,
        "average_excess_return_after_cost": excess,
    }


def _yearly_rows(model: str) -> list[dict[str, object]]:
    rows = []
    for year, excess in [(2022, -0.01), (2023, 0.05), (2024, 0.08), (2025, 0.12)]:
        rows.append(
            {
                "ranking_model": model,
                "year": year,
                "horizon_days": 60,
                "top_n": 5,
                "cost_bps": 50,
                "average_excess_return_after_cost": excess,
            }
        )
    return rows


def _regime_rows(model: str) -> list[dict[str, object]]:
    return [
        {
            "ranking_model": model,
            "regime_name": "benchmark_60d_return_negative",
            "horizon_days": 60,
            "top_n": 5,
            "cost_bps": 50,
            "average_excess_return_after_cost": 0.02,
            "positive_excess_basket_rate": 0.6,
        },
        {
            "ranking_model": model,
            "regime_name": "high_volatility",
            "horizon_days": 60,
            "top_n": 5,
            "cost_bps": 50,
            "average_excess_return_after_cost": 0.01,
            "positive_excess_basket_rate": 0.55,
        },
    ]


def _sector_rows(model: str) -> list[dict[str, object]]:
    return [
        {
            "ranking_model": model,
            "horizon_days": 60,
            "top_n": 5,
            "sector": "semiconductors",
            "selection_share": 0.22,
        },
        {
            "ranking_model": model,
            "horizon_days": 60,
            "top_n": 5,
            "sector": "unknown",
            "selection_share": 0.18,
        },
    ]


def _fixture_inputs(*, oos_count: int = 13) -> dict[str, object]:
    risk_rows = [
        _risk_summary_row(
            model="liquidity_heavy",
            rule="no_filter",
            total=38.9,
            excess=36.0,
            dd=-0.46,
            rdd=84.0,
            turnover=0.72,
        ),
        _risk_summary_row(
            model="liquidity_heavy",
            rule="keep_existing_if_still_top_20",
            total=57.4,
            excess=54.0,
            dd=-0.39,
            rdd=145.0,
            turnover=0.48,
        ),
        _risk_summary_row(
            model="momentum_trend_liquidity_equal",
            rule="no_filter",
            total=33.8,
            excess=31.0,
            dd=-0.45,
            rdd=75.0,
            turnover=0.70,
        ),
        _risk_summary_row(
            model="momentum_trend_liquidity_equal",
            rule="keep_existing_if_still_top_10",
            total=40.2,
            excess=31.0,
            dd=-0.34,
            rdd=119.0,
            turnover=0.50,
        ),
        _risk_summary_row(
            model="no_risk_no_pullback",
            rule="no_filter",
            total=29.8,
            excess=27.0,
            dd=-0.39,
            rdd=75.0,
            turnover=0.68,
        ),
        _risk_summary_row(
            model="no_risk_no_pullback",
            rule="skip_negative_benchmark_60d",
            total=27.9,
            excess=25.0,
            dd=-0.27,
            rdd=104.0,
            turnover=0.58,
        ),
    ]
    risk_summary = pd.DataFrame(risk_rows)
    oos = pd.DataFrame(
        [
            _oos_row(model="liquidity_heavy", completed=oos_count, excess=0.14),
            _oos_row(model="momentum_trend_liquidity_equal", completed=oos_count, excess=0.10),
            _oos_row(model="no_risk_no_pullback", completed=oos_count, excess=0.11),
        ]
    )
    yearly = pd.DataFrame(
        _yearly_rows("liquidity_heavy")
        + _yearly_rows("momentum_trend_liquidity_equal")
        + _yearly_rows("no_risk_no_pullback")
    )
    regime = pd.DataFrame(
        _regime_rows("liquidity_heavy")
        + _regime_rows("momentum_trend_liquidity_equal")
        + _regime_rows("no_risk_no_pullback")
    )
    sector = pd.DataFrame(
        _sector_rows("liquidity_heavy")
        + _sector_rows("momentum_trend_liquidity_equal")
        + _sector_rows("no_risk_no_pullback")
    )
    return {
        "decision_gate_report": {"overall_verdict": "VALIDATION_COMPLETE_NOT_PRODUCTION_READY"},
        "risk_controlled_portfolio_summary": risk_summary,
        "ranking_robustness_oos": oos,
        "ranking_robustness_yearly": yearly,
        "ranking_robustness_regime": regime,
        "ranking_robustness_sector": sector,
    }


def test_readiness_status_is_classified_correctly() -> None:
    summary, _ = build_paper_readiness_summary(_fixture_inputs(), REVIEW_CONFIG, GENERATED_AT)
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert set(summary["readiness_status"]).issubset(
        {"PAPER_WATCHLIST", "NEEDS_MORE_VALIDATION", "REJECTED_FOR_NOW", "BLOCKED_BY_RISK"}
    )
    assert "PAPER_READY" not in set(summary["readiness_status"])


def test_high_drawdown_configuration_blocked_or_needs_validation() -> None:
    summary, stress_rows = build_paper_readiness_summary(_fixture_inputs(), REVIEW_CONFIG, GENERATED_AT)
    stress = pd.DataFrame(stress_rows, columns=STRESS_COLUMNS)
    row = summary[
        summary["candidate_name"] == "liquidity_heavy_keep_existing_if_still_top_20_60d_top5_50bps"
    ].iloc[0]
    assert row["readiness_status"] in {"BLOCKED_BY_RISK", "NEEDS_MORE_VALIDATION"}
    dd_stress = stress[
        (stress["candidate_name"] == row["candidate_name"]) & (stress["stress_test_name"] == "drawdown_stress")
    ].iloc[0]
    assert dd_stress["pass_fail"] in {"fail", "warning"}


def test_small_oos_sample_blocks_paper_gate() -> None:
    inputs = _fixture_inputs(oos_count=5)
    summary, stress_rows = build_paper_readiness_summary(inputs, REVIEW_CONFIG, GENERATED_AT)
    stress = pd.DataFrame(stress_rows, columns=STRESS_COLUMNS)
    gate = build_paper_readiness_gate(summary, stress, inputs, REVIEW_CONFIG, GENERATED_AT)
    paper_gate = gate[gate["gate_name"] == "paper_trading_gate"].iloc[0]
    oos_gate = gate[gate["gate_name"] == "oos_sufficiency_gate"].iloc[0]
    assert paper_gate["gate_status"] == "BLOCKED"
    assert oos_gate["gate_status"] == "BLOCKED"


def test_candidate_gate_can_be_watch() -> None:
    inputs = _fixture_inputs()
    summary, stress_rows = build_paper_readiness_summary(inputs, REVIEW_CONFIG, GENERATED_AT)
    stress = pd.DataFrame(stress_rows, columns=STRESS_COLUMNS)
    gate = build_paper_readiness_gate(summary, stress, inputs, REVIEW_CONFIG, GENERATED_AT)
    candidate_gate = gate[gate["gate_name"] == "candidate_portfolio_gate"].iloc[0]
    assert candidate_gate["gate_status"] == "WATCH"


def test_live_gate_is_always_blocked() -> None:
    inputs = _fixture_inputs()
    summary, stress_rows = build_paper_readiness_summary(inputs, REVIEW_CONFIG, GENERATED_AT)
    stress = pd.DataFrame(stress_rows, columns=STRESS_COLUMNS)
    gate = build_paper_readiness_gate(summary, stress, inputs, REVIEW_CONFIG, GENERATED_AT)
    live_gate = gate[gate["gate_name"] == "live_trading_gate"].iloc[0]
    assert live_gate["gate_status"] == "BLOCKED"


def test_stress_test_pass_fail_is_deterministic() -> None:
    first = run_paper_readiness_review(
        inputs=_fixture_inputs(),
        review_config=REVIEW_CONFIG,
        generated_at=GENERATED_AT,
    )
    second = run_paper_readiness_review(
        inputs=_fixture_inputs(),
        review_config=REVIEW_CONFIG,
        generated_at=GENERATED_AT,
    )
    assert first["candidate_stress_test_results"].equals(second["candidate_stress_test_results"])


def test_required_columns_present() -> None:
    results = run_paper_readiness_review(
        inputs=_fixture_inputs(),
        review_config=REVIEW_CONFIG,
        generated_at=GENERATED_AT,
    )
    assert list(results["paper_readiness_summary"].columns) == SUMMARY_COLUMNS
    assert list(results["candidate_stress_test_results"].columns) == STRESS_COLUMNS
    assert list(results["paper_readiness_gate"].columns) == GATE_COLUMNS


def test_missing_input_produces_valid_empty_report() -> None:
    results = run_paper_readiness_review(
        inputs={},
        review_config=REVIEW_CONFIG,
        generated_at=GENERATED_AT,
    )
    assert results["paper_readiness_report"]["status"] == "INSUFFICIENT_INPUT"
    assert results["paper_readiness_summary"].empty


def test_forbidden_language_not_in_report() -> None:
    results = run_paper_readiness_review(
        inputs=_fixture_inputs(),
        review_config=REVIEW_CONFIG,
        generated_at=GENERATED_AT,
    )
    report = results["paper_readiness_report"]
    text_parts = [
        *(str(item) for item in report.get("blocking_risks", [])),
        *(str(item) for item in report.get("do_not_do_next", [])),
        *(str(item) for item in report.get("limitations", [])),
        *(str(item) for item in report.get("interpretation_guardrails", [])),
        *(str(item) for item in report.get("stress_test_findings", [])),
        report.get("recommended_next_big_step", ""),
        report.get("overall_verdict", ""),
    ]
    report_text = " ".join(text_parts).lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            continue
        assert token not in report_text


def test_model_scoring_files_are_unchanged_after_paper_readiness_run(tmp_path: Path) -> None:
    before = _hashes(PROTECTED_SCORING_FILES)
    inputs = _fixture_inputs()
    for key, value in inputs.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(tmp_path / f"{key}.csv", index=False)
        elif isinstance(value, dict):
            (tmp_path / f"{key}.json").write_text(json.dumps(value), encoding="utf-8")

    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path,
        paper_readiness_review=PaperReadinessReviewConfig(enabled=True),
    )
    update_paper_readiness_review(config, GENERATED_AT)
    after = _hashes(PROTECTED_SCORING_FILES)
    assert before == after
    report = json.loads((tmp_path / "paper_readiness_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "SUCCESS"
    assert report["overall_verdict"] == "CANDIDATES_IDENTIFIED_NOT_PAPER_READY"


def test_classify_readiness_status_never_returns_paper_ready_from_helper() -> None:
    stress_rows = [{"pass_fail": "pass"}]
    status = classify_readiness_status(
        stress_rows=stress_rows,
        blocking_risks=[],
        readiness_score=90.0,
    )
    assert status in {"PAPER_WATCHLIST", "NEEDS_MORE_VALIDATION"}
