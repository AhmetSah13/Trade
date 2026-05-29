from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import DecisionGateReviewConfig, ScoringConfig
from src.stock_scoring.decision_gate_review import (
    CANDIDATE_COLUMNS,
    REJECTED_COLUMNS,
    SUMMARY_COLUMNS,
    build_candidate_configurations,
    build_decision_summary,
    build_rejected_configurations,
    evidence_level_from_metrics,
    run_decision_gate_review,
    update_decision_gate_review,
)
from src.stock_scoring.score_return_validation import FORBIDDEN_LANGUAGE

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]

GENERATED_AT = "2026-01-01T00:00:00+00:00"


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
        "average_turnover": 0.6,
        "average_exposure": 0.9,
        "completed_rebalance_count": 49,
    }


def _fixture_inputs() -> dict[str, object]:
    risk_summary = pd.DataFrame(
        [
            _risk_summary_row(
                model="liquidity_heavy",
                rule="no_filter",
                total=38.9,
                excess=36.0,
                dd=-0.46,
                rdd=84.0,
            ),
            _risk_summary_row(
                model="liquidity_heavy",
                rule="combined_regime_filter",
                total=19.0,
                excess=17.0,
                dd=-0.20,
                rdd=95.0,
            ),
            _risk_summary_row(
                model="liquidity_heavy",
                rule="half_exposure_negative_benchmark_60d",
                total=38.0,
                excess=35.0,
                dd=-0.37,
                rdd=102.0,
            ),
            _risk_summary_row(
                model="liquidity_heavy",
                rule="keep_existing_if_still_top_20",
                total=57.4,
                excess=54.0,
                dd=-0.39,
                rdd=145.0,
            ),
            _risk_summary_row(
                model="no_risk_no_pullback",
                rule="skip_negative_benchmark_60d",
                total=27.9,
                excess=25.0,
                dd=-0.27,
                rdd=104.0,
            ),
            _risk_summary_row(
                model="momentum_trend_liquidity_equal",
                rule="keep_existing_if_still_top_10",
                total=40.2,
                excess=31.0,
                dd=-0.34,
                rdd=119.0,
            ),
            _risk_summary_row(
                model="no_risk_no_pullback",
                rule="combined_regime_filter",
                total=15.9,
                excess=14.0,
                dd=-0.15,
                rdd=104.0,
            ),
            _risk_summary_row(
                model="production_final_score",
                rule="no_filter",
                total=4.2,
                excess=1.3,
                dd=-0.34,
                rdd=12.0,
            ),
        ]
    )
    oos = pd.DataFrame(
        [
            {
                "ranking_model": "liquidity_heavy",
                "split_name": "out_of_sample",
                "horizon_days": 60,
                "top_n": 5,
                "cost_bps": 50,
                "average_excess_return_after_cost": 0.14,
            },
            {
                "ranking_model": "production_final_score",
                "split_name": "out_of_sample",
                "horizon_days": 60,
                "top_n": 5,
                "cost_bps": 50,
                "average_excess_return_after_cost": 0.001,
            },
        ]
    )
    return {
        "score_diagnostics_report": {
            "key_findings": [
                "Horizon 20d Candidate excess (-0.0084) trails Avoid (0.0031).",
                "Horizon 60d Candidate excess (-0.0105) trails Avoid (0.0082).",
            ]
        },
        "ranking_robustness_report": {
            "yearly_findings": ["liquidity_heavy shows positive 60d Top-5 excess in all available years."],
            "out_of_sample_findings": [
                "liquidity_heavy retains higher out-of-sample 60d Top-5 excess after cost than production baseline."
            ],
            "regime_findings": [],
            "sector_concentration_findings": [
                "momentum_trend_liquidity_equal shows sector concentration risk: unknown share 0.46."
            ],
        },
        "ranking_portfolio_report": {
            "promising_findings": ["liquidity_heavy shows positive total return at 60d Top-5 with 50 bps cost."],
            "benchmark_relative_findings": [
                "liquidity_heavy total excess return exceeds production baseline at 60d Top-5 with 50 bps cost."
            ],
        },
        "risk_controlled_portfolio_report": {
            "promising_findings": [
                "liquidity_heavy keep_existing_if_still_top_20 top_n=5 improves return_to_drawdown versus no_filter."
            ],
            "best_drawdown_reduction": [
                {
                    "ranking_model": "liquidity_heavy",
                    "risk_control_rule": "combined_regime_filter",
                    "drawdown_improvement": 0.26,
                }
            ],
            "weak_findings": ["liquidity_heavy with no_filter still shows deep drawdown (-0.4619)."],
        },
        "risk_controlled_portfolio_summary": risk_summary,
        "ranking_robustness_oos": oos,
    }


def test_decision_summary_has_required_columns() -> None:
    inputs = _fixture_inputs()
    candidates = build_candidate_configurations(inputs, GENERATED_AT)
    summary = build_decision_summary(inputs, candidates, GENERATED_AT)
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert set(summary["decision_area"]) >= {
        "production_final_score_change",
        "candidate_label_as_selector",
        "ranking_first_strategy",
        "live_or_paper_readiness",
    }


def test_candidate_configuration_scoring_is_deterministic() -> None:
    inputs = _fixture_inputs()
    first = build_candidate_configurations(inputs, GENERATED_AT)
    second = build_candidate_configurations(inputs, GENERATED_AT)
    assert first.equals(second)


def test_high_drawdown_configuration_is_flagged() -> None:
    inputs = _fixture_inputs()
    candidates = build_candidate_configurations(inputs, GENERATED_AT)
    row = candidates[candidates["candidate_name"] == "liquidity_heavy_no_filter_60d_top5_50bps"].iloc[0]
    assert "HIGH_DRAWDOWN" in str(row["blocking_risks"])


def test_candidate_label_selector_is_rejected_for_now() -> None:
    inputs = _fixture_inputs()
    candidates = build_candidate_configurations(inputs, GENERATED_AT)
    summary = build_decision_summary(inputs, candidates, GENERATED_AT)
    row = summary[summary["decision_area"] == "candidate_label_as_selector"].iloc[0]
    assert row["decision"] == "REJECTED_FOR_NOW"


def test_ranking_first_strategy_is_candidate_for_further_validation() -> None:
    inputs = _fixture_inputs()
    candidates = build_candidate_configurations(inputs, GENERATED_AT)
    summary = build_decision_summary(inputs, candidates, GENERATED_AT)
    row = summary[summary["decision_area"] == "ranking_first_strategy"].iloc[0]
    assert row["decision"] == "CANDIDATE_FOR_FURTHER_VALIDATION"


def test_live_paper_readiness_is_blocked() -> None:
    inputs = _fixture_inputs()
    candidates = build_candidate_configurations(inputs, GENERATED_AT)
    summary = build_decision_summary(inputs, candidates, GENERATED_AT)
    row = summary[summary["decision_area"] == "live_or_paper_readiness"].iloc[0]
    assert row["decision"] == "BLOCKED_BY_INSUFFICIENT_EVIDENCE"


def test_empty_input_produces_valid_empty_report() -> None:
    results = run_decision_gate_review(inputs={}, generated_at=GENERATED_AT)
    assert results["decision_gate_report"]["status"] == "INSUFFICIENT_INPUT"
    assert results["decision_gate_summary"].empty


def test_forbidden_language_not_in_report() -> None:
    results = run_decision_gate_review(inputs=_fixture_inputs(), generated_at=GENERATED_AT)
    report = results["decision_gate_report"]
    text_parts = [
        *(str(item) for item in report.get("strongest_evidence", [])),
        *(str(item) for item in report.get("weakest_evidence", [])),
        *(str(item) for item in report.get("do_not_do_next", [])),
        *(str(item) for item in report.get("limitations", [])),
        *(str(item) for item in report.get("interpretation_guardrails", [])),
        report.get("recommended_next_big_step", ""),
    ]
    report_text = " ".join(text_parts).lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            continue
        assert token not in report_text


def test_model_scoring_files_are_unchanged_after_decision_gate_run(tmp_path: Path) -> None:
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
        decision_gate_review=DecisionGateReviewConfig(enabled=True),
    )
    # write expected filenames for loader
    mapping = {
        "risk_controlled_portfolio_summary.csv": inputs["risk_controlled_portfolio_summary"],
        "ranking_robustness_oos.csv": inputs["ranking_robustness_oos"],
    }
    for name, frame in mapping.items():
        frame.to_csv(tmp_path / name, index=False)
    for name in [
        "score_diagnostics_report.json",
        "ranking_robustness_report.json",
        "ranking_portfolio_report.json",
        "risk_controlled_portfolio_report.json",
    ]:
        src = tmp_path / name.replace(".json", ".json")
        if not src.exists():
            key = name.replace(".json", "")
            (tmp_path / name).write_text(json.dumps(inputs.get(key, {})), encoding="utf-8")

    update_decision_gate_review(config, GENERATED_AT)
    after = _hashes(PROTECTED_SCORING_FILES)
    assert before == after
    report = json.loads((tmp_path / "decision_gate_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "SUCCESS"


def test_evidence_level_scoring_is_consistent() -> None:
    assert evidence_level_from_metrics(
        excess_total_return=0.2,
        max_drawdown=-0.2,
        return_to_drawdown_ratio=100.0,
        oos_result=0.05,
        blocking_risks=[],
    ) == "HIGH"
    assert evidence_level_from_metrics(
        excess_total_return=0.1,
        max_drawdown=-0.5,
        return_to_drawdown_ratio=10.0,
        oos_result=-0.01,
        blocking_risks=["HIGH_DRAWDOWN"],
    ) in {"LOW", "INSUFFICIENT", "MEDIUM"}


def test_rejected_configurations_include_production_and_high_drawdown() -> None:
    inputs = _fixture_inputs()
    candidates = build_candidate_configurations(inputs, GENERATED_AT)
    rejected = build_rejected_configurations(candidates, inputs, GENERATED_AT)
    assert list(rejected.columns) == REJECTED_COLUMNS
    assert (rejected["rejection_type"] == "HIGH_DRAWDOWN").any()
    assert (rejected["configuration_name"] == "production_final_score_no_filter_60d_top5_50bps").any()
