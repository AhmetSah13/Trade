from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import PaperReadinessReviewConfig, ScoringConfig
from .decision_gate_review import lookup_oos_split, lookup_portfolio_row
from .score_return_validation import FORBIDDEN_LANGUAGE, INTERPRETATION_GUARDRAILS, _sanitize_report

READINESS_STATUSES = frozenset(
    {
        "PAPER_READY",
        "PAPER_WATCHLIST",
        "NEEDS_MORE_VALIDATION",
        "REJECTED_FOR_NOW",
        "BLOCKED_BY_RISK",
    }
)

GATE_STATUSES = frozenset({"PASS", "WATCH", "BLOCKED", "NOT_APPLICABLE"})

SUMMARY_COLUMNS = [
    "generated_at",
    "candidate_name",
    "ranking_model",
    "risk_control_rule",
    "horizon_days",
    "top_n",
    "cost_bps",
    "readiness_status",
    "readiness_score",
    "total_return",
    "excess_total_return",
    "max_drawdown",
    "return_to_drawdown_ratio",
    "positive_period_rate",
    "average_turnover",
    "average_exposure",
    "oos_sample_count",
    "oos_result",
    "yearly_consistency_score",
    "regime_consistency_score",
    "sector_concentration_risk",
    "blocking_risks",
    "required_before_paper",
]

STRESS_COLUMNS = [
    "generated_at",
    "candidate_name",
    "stress_test_name",
    "stress_test_result",
    "metric_name",
    "metric_value",
    "threshold_value",
    "pass_fail",
    "diagnostic_note",
]

GATE_COLUMNS = [
    "generated_at",
    "gate_name",
    "gate_status",
    "required_condition",
    "current_evidence",
    "blocking_reason",
    "next_action",
]

DEFAULT_CANDIDATE_SPECS: tuple[dict[str, object], ...] = (
    {
        "candidate_name": "liquidity_heavy_keep_existing_if_still_top_20_60d_top5_50bps",
        "ranking_model": "liquidity_heavy",
        "risk_control_rule": "keep_existing_if_still_top_20",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
    {
        "candidate_name": "momentum_trend_liquidity_equal_keep_existing_if_still_top_10_60d_top5_50bps",
        "ranking_model": "momentum_trend_liquidity_equal",
        "risk_control_rule": "keep_existing_if_still_top_10",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
    {
        "candidate_name": "no_risk_no_pullback_skip_negative_benchmark_60d_top5_50bps",
        "ranking_model": "no_risk_no_pullback",
        "risk_control_rule": "skip_negative_benchmark_60d",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
)

DO_NOT_DO_NEXT = [
    "Do not start paper trading or live execution from paper-readiness review outputs alone.",
    "Do not replace production final_score without expanded OOS and drawdown governance approval.",
    "Do not treat PAPER_WATCHLIST as broker-ready or auto-order authorization.",
    "Do not promote ranking-first configurations without sector mapping and PIT data improvements.",
    "Do not use Candidate label as a primary investment selector.",
]

LIMITATIONS = [
    "Paper-readiness review is extended validation synthesis; it does not execute trades or connect to brokers.",
    "Out-of-sample completed rebalance counts remain below paper-stage minimum thresholds in current evidence.",
    "Sector mapping gaps, simplified friction, and local snapshot PIT limits remain unresolved.",
    "This report identifies monitoring candidates only; it is not a deployment authorization.",
]

MINIMUM_REQUIREMENTS_BEFORE_PAPER = [
    "Expand out-of-sample replay to at least 24+ completed rebalance baskets per evaluated configuration.",
    "Define and enforce explicit drawdown governance thresholds before any paper-stage discussion.",
    "Improve sector mapping coverage and reduce Unknown sector concentration in selection diagnostics.",
    "Reduce PIT/survivorship limitations or document explicit accepted research risk.",
    "Upgrade execution/friction assumptions beyond fixed bps cost sensitivity checks.",
    "Paper stage must remain manual monitoring / dry-run without automatic order routing.",
]


def resolve_candidate_specs(config_names: tuple[str, ...] | None) -> tuple[dict[str, object], ...]:
    if not config_names:
        return DEFAULT_CANDIDATE_SPECS
    index = _candidate_spec_index()
    resolved: list[dict[str, object]] = []
    for name in config_names:
        spec = index.get(name)
        if spec is None:
            parsed = _parse_candidate_config_name(name)
            if parsed is not None:
                resolved.append(parsed)
            continue
        resolved.append(dict(spec))
    return tuple(resolved) if resolved else DEFAULT_CANDIDATE_SPECS


def load_paper_readiness_inputs(output_dir: Path) -> dict[str, object]:
    files = {
        "decision_gate_report": "decision_gate_report.json",
        "candidate_portfolio_configurations": "candidate_portfolio_configurations.csv",
        "rejected_configurations": "rejected_configurations.csv",
        "risk_controlled_portfolio_summary": "risk_controlled_portfolio_summary.csv",
        "risk_controlled_portfolio_equity": "risk_controlled_portfolio_equity.csv",
        "risk_controlled_portfolio_trades": "risk_controlled_portfolio_trades.csv",
        "ranking_portfolio_summary": "ranking_portfolio_summary.csv",
        "ranking_robustness_oos": "ranking_robustness_oos.csv",
        "ranking_robustness_yearly": "ranking_robustness_yearly.csv",
        "ranking_robustness_regime": "ranking_robustness_regime.csv",
        "ranking_robustness_sector": "ranking_robustness_sector.csv",
        "historical_score_return_detail": "historical_score_return_detail.csv",
        "historical_replay_scores": "historical_replay_scores.csv",
    }
    loaded: dict[str, object] = {}
    for key, name in files.items():
        path = output_dir / name
        if not path.exists():
            loaded[key] = pd.DataFrame() if name.endswith(".csv") else {}
            continue
        if name.endswith(".csv"):
            loaded[key] = pd.read_csv(path)
        else:
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def build_candidate_stress_tests(
    spec: dict[str, object],
    inputs: dict[str, object],
    review_config: PaperReadinessReviewConfig,
    generated_at: str,
) -> list[dict[str, object]]:
    risk_summary = _as_dataframe(inputs.get("risk_controlled_portfolio_summary"))
    oos_df = _as_dataframe(inputs.get("ranking_robustness_oos"))
    yearly_df = _as_dataframe(inputs.get("ranking_robustness_yearly"))
    regime_df = _as_dataframe(inputs.get("ranking_robustness_regime"))
    sector_df = _as_dataframe(inputs.get("ranking_robustness_sector"))

    model = str(spec["ranking_model"])
    rule = str(spec["risk_control_rule"])
    horizon = int(spec["horizon_days"])
    top_n = int(spec["top_n"])
    cost_bps = int(spec["cost_bps"])
    candidate_name = str(spec["candidate_name"])

    row = lookup_portfolio_row(
        risk_summary,
        ranking_model=model,
        risk_control_rule=rule,
        horizon_days=horizon,
        top_n=top_n,
        cost_bps=cost_bps,
    )
    no_filter_row = lookup_portfolio_row(
        risk_summary,
        ranking_model=model,
        risk_control_rule="no_filter",
        horizon_days=horizon,
        top_n=top_n,
        cost_bps=cost_bps,
    )

    max_dd = _float_or_none(row.get("max_drawdown") if row is not None else None)
    total_return = _float_or_none(row.get("total_return") if row is not None else None)
    turnover = _float_or_none(row.get("average_turnover") if row is not None else None)
    exposure = _float_or_none(row.get("average_exposure") if row is not None else None)
    no_filter_return = _float_or_none(no_filter_row.get("total_return") if no_filter_row is not None else None)
    no_filter_turnover = _float_or_none(
        no_filter_row.get("average_turnover") if no_filter_row is not None else None
    )

    oos_row = _lookup_oos_row(oos_df, model, horizon, top_n, cost_bps)
    oos_count = int(oos_row.get("completed_basket_count", 0)) if oos_row is not None else 0
    oos_excess = _float_or_none(
        oos_row.get("average_excess_return_after_cost") if oos_row is not None else None
    )

    rows: list[dict[str, object]] = []
    rows.append(_drawdown_stress_row(candidate_name, generated_at, max_dd, review_config))
    rows.append(
        _return_preservation_stress_row(
            candidate_name,
            generated_at,
            total_return,
            no_filter_return,
        )
    )
    rows.append(
        _oos_sufficiency_stress_row(
            candidate_name,
            generated_at,
            oos_count,
            review_config.min_oos_rebalances_for_paper,
        )
    )
    rows.extend(
        _yearly_consistency_stress_rows(
            candidate_name,
            generated_at,
            yearly_df,
            model,
            horizon,
            top_n,
            cost_bps,
        )
    )
    rows.extend(
        _regime_stress_rows(
            candidate_name,
            generated_at,
            regime_df,
            model,
            horizon,
            top_n,
            cost_bps,
            oos_excess,
        )
    )
    rows.extend(
        _sector_concentration_stress_rows(
            candidate_name,
            generated_at,
            sector_df,
            model,
            horizon,
            top_n,
            review_config.max_single_sector_share,
        )
    )
    rows.extend(
        _turnover_cost_stress_rows(
            candidate_name,
            generated_at,
            rule,
            turnover,
            no_filter_turnover,
            cost_bps,
        )
    )
    rows.append(
        _exposure_realism_stress_row(
            candidate_name,
            generated_at,
            exposure,
            max_dd,
        )
    )
    return rows


def classify_readiness_status(
    *,
    stress_rows: list[dict[str, object]],
    blocking_risks: list[str],
    readiness_score: float,
) -> str:
    fail_count = sum(1 for row in stress_rows if row.get("pass_fail") == "fail")
    warning_count = sum(1 for row in stress_rows if row.get("pass_fail") == "warning")
    caution_count = sum(1 for row in stress_rows if row.get("pass_fail") == "caution")

    if "SEVERE_DRAWDOWN" in blocking_risks or "RETURN_KILLED_BY_FILTER" in blocking_risks:
        return "BLOCKED_BY_RISK"
    if fail_count >= 3:
        return "REJECTED_FOR_NOW"
    if fail_count >= 2:
        return "NEEDS_MORE_VALIDATION"
    if fail_count == 0 and readiness_score >= 65 and "SEVERE_DRAWDOWN" not in blocking_risks:
        return "PAPER_WATCHLIST"
    if readiness_score >= 62 and fail_count <= 1 and warning_count <= 2 and caution_count <= 2:
        return "PAPER_WATCHLIST"
    if fail_count >= 1 or warning_count >= 3:
        return "NEEDS_MORE_VALIDATION"
    if readiness_score >= 55:
        return "PAPER_WATCHLIST"
    return "NEEDS_MORE_VALIDATION"


def compute_readiness_score(stress_rows: list[dict[str, object]], metrics: dict[str, object]) -> float:
    score = 40.0
    for row in stress_rows:
        outcome = str(row.get("pass_fail", ""))
        if outcome == "pass":
            score += 6.0
        elif outcome == "caution":
            score -= 4.0
        elif outcome == "warning":
            score -= 6.0
        elif outcome == "fail":
            score -= 12.0
    rdd = _float_or_none(metrics.get("return_to_drawdown_ratio"))
    if rdd is not None:
        score += min(15.0, rdd / 10.0)
    oos = _float_or_none(metrics.get("oos_result"))
    if oos is not None and oos > 0:
        score += 5.0
    return round(max(0.0, min(79.0, score)), 2)


def build_paper_readiness_summary(
    inputs: dict[str, object],
    review_config: PaperReadinessReviewConfig,
    generated_at: str,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    specs = resolve_candidate_specs(review_config.candidate_configurations)
    risk_summary = _as_dataframe(inputs.get("risk_controlled_portfolio_summary"))
    oos_df = _as_dataframe(inputs.get("ranking_robustness_oos"))
    yearly_df = _as_dataframe(inputs.get("ranking_robustness_yearly"))
    regime_df = _as_dataframe(inputs.get("ranking_robustness_regime"))
    sector_df = _as_dataframe(inputs.get("ranking_robustness_sector"))

    summary_rows: list[dict[str, object]] = []
    all_stress: list[dict[str, object]] = []

    for spec in specs:
        model = str(spec["ranking_model"])
        rule = str(spec["risk_control_rule"])
        horizon = int(spec["horizon_days"])
        top_n = int(spec["top_n"])
        cost_bps = int(spec["cost_bps"])
        candidate_name = str(spec["candidate_name"])

        row = lookup_portfolio_row(
            risk_summary,
            ranking_model=model,
            risk_control_rule=rule,
            horizon_days=horizon,
            top_n=top_n,
            cost_bps=cost_bps,
        )
        oos_row = _lookup_oos_row(oos_df, model, horizon, top_n, cost_bps)
        oos_count = int(oos_row.get("completed_basket_count", 0)) if oos_row is not None else 0
        oos_result = _float_or_none(
            oos_row.get("average_excess_return_after_cost") if oos_row is not None else None
        )

        stress_rows = build_candidate_stress_tests(spec, inputs, review_config, generated_at)
        all_stress.extend(stress_rows)

        metrics = _metrics_from_portfolio_row(row)
        metrics["oos_result"] = oos_result
        blocking_risks = _blocking_risks_from_stress(stress_rows, review_config)
        readiness_score = compute_readiness_score(stress_rows, metrics)
        readiness_status = classify_readiness_status(
            stress_rows=stress_rows,
            blocking_risks=blocking_risks,
            readiness_score=readiness_score,
        )
        if readiness_status == "PAPER_READY":
            readiness_status = "PAPER_WATCHLIST"

        summary_rows.append(
            {
                "generated_at": generated_at,
                "candidate_name": candidate_name,
                "ranking_model": model,
                "risk_control_rule": rule,
                "horizon_days": horizon,
                "top_n": top_n,
                "cost_bps": cost_bps,
                "readiness_status": readiness_status,
                "readiness_score": readiness_score,
                "total_return": metrics["total_return"],
                "excess_total_return": metrics["excess_total_return"],
                "max_drawdown": metrics["max_drawdown"],
                "return_to_drawdown_ratio": metrics["return_to_drawdown_ratio"],
                "positive_period_rate": metrics["positive_period_rate"],
                "average_turnover": metrics["average_turnover"],
                "average_exposure": metrics["average_exposure"],
                "oos_sample_count": oos_count,
                "oos_result": oos_result,
                "yearly_consistency_score": _yearly_consistency_score(
                    yearly_df, model, horizon, top_n, cost_bps
                ),
                "regime_consistency_score": _regime_consistency_score(
                    regime_df, model, horizon, top_n, cost_bps
                ),
                "sector_concentration_risk": _sector_concentration_label(
                    sector_df, model, horizon, top_n, review_config.max_single_sector_share
                ),
                "blocking_risks": "; ".join(blocking_risks),
                "required_before_paper": "; ".join(_required_before_paper(blocking_risks)),
            }
        )

    frame = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS) if summary_rows else _empty_summary_frame()
    return frame, all_stress


def build_paper_readiness_gate(
    summary_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    inputs: dict[str, object],
    review_config: PaperReadinessReviewConfig,
    generated_at: str,
) -> pd.DataFrame:
    max_oos = 0
    if not summary_df.empty and "oos_sample_count" in summary_df.columns:
        max_oos = int(pd.to_numeric(summary_df["oos_sample_count"], errors="coerce").max() or 0)
    min_oos = review_config.min_oos_rebalances_for_paper
    fail_stress = 0
    if not stress_df.empty:
        fail_stress = int((stress_df["pass_fail"] == "fail").sum())
    watch_candidates = 0
    if not summary_df.empty:
        watch_candidates = int(summary_df["readiness_status"].isin(["PAPER_WATCHLIST"]).sum())

    decision_gate = inputs.get("decision_gate_report")
    if not isinstance(decision_gate, dict):
        decision_gate = {}

    rows = [
        _gate_row(
            generated_at=generated_at,
            gate_name="scoring_model_change_gate",
            gate_status="BLOCKED",
            required_condition="Expanded OOS, drawdown governance, and production uplift evidence.",
            current_evidence=str(
                decision_gate.get("overall_verdict", "VALIDATION_COMPLETE_NOT_PRODUCTION_READY")
            ),
            blocking_reason="Production final_score change remains blocked by insufficient evidence.",
            next_action="Continue ranking-first validation; do not change production scoring formula.",
        ),
        _gate_row(
            generated_at=generated_at,
            gate_name="paper_trading_gate",
            gate_status="WATCH" if watch_candidates > 0 and max_oos >= 12 else "BLOCKED",
            required_condition=f">= {min_oos} completed OOS rebalance baskets and drawdown governance.",
            current_evidence=f"Max OOS completed baskets={max_oos}; watchlist candidates={watch_candidates}.",
            blocking_reason=(
                "OOS sample below paper minimum and drawdown stress unresolved."
                if max_oos < min_oos
                else "Candidates may be monitored only; not paper-ready."
            ),
            next_action="Extended OOS expansion and manual dry-run design before any paper discussion.",
        ),
        _gate_row(
            generated_at=generated_at,
            gate_name="live_trading_gate",
            gate_status="BLOCKED",
            required_condition="Paper-stage monitoring with sustained evidence and execution realism.",
            current_evidence="No paper-stage evidence exists.",
            blocking_reason="Live/broker execution is not supported at this validation stage.",
            next_action="Do not pursue live integration.",
        ),
        _gate_row(
            generated_at=generated_at,
            gate_name="candidate_portfolio_gate",
            gate_status="WATCH" if watch_candidates > 0 else "BLOCKED",
            required_condition="Top candidate configurations pass extended stress tests with acceptable drawdown.",
            current_evidence=(
                f"{watch_candidates} configuration(s) on paper watchlist; "
                f"{len(summary_df)} evaluated."
            ),
            blocking_reason="Drawdown and OOS size prevent promotion beyond watchlist.",
            next_action="Prioritize top watchlist candidate for extended OOS and governance design.",
        ),
        _gate_row(
            generated_at=generated_at,
            gate_name="oos_sufficiency_gate",
            gate_status="BLOCKED" if max_oos < min_oos else "WATCH",
            required_condition=f">= {min_oos} completed OOS rebalance baskets.",
            current_evidence=f"Best observed completed_basket_count={max_oos}.",
            blocking_reason="Out-of-sample window remains too small for paper-readiness.",
            next_action="Extend historical replay and OOS split coverage.",
        ),
        _gate_row(
            generated_at=generated_at,
            gate_name="risk_governance_gate",
            gate_status="BLOCKED" if fail_stress >= 3 else "WATCH",
            required_condition="Explicit drawdown, exposure, and turnover governance thresholds enforced.",
            current_evidence=f"Stress test failures across candidates={fail_stress}.",
            blocking_reason="Drawdown stress and return preservation trade-offs not fully governed.",
            next_action="Define hard drawdown limits and de-risking rules before paper stage.",
        ),
        _gate_row(
            generated_at=generated_at,
            gate_name="data_quality_gate",
            gate_status="WATCH",
            required_condition="Sector mapping and validation input completeness.",
            current_evidence="Sector Unknown shares and partial mapping remain in upstream diagnostics.",
            blocking_reason="Data quality gaps affect concentration and regime interpretation.",
            next_action="Improve ticker sector mapping and validation coverage.",
        ),
        _gate_row(
            generated_at=generated_at,
            gate_name="pit_survivorship_gate",
            gate_status="BLOCKED",
            required_condition="Point-in-time universe membership with survivorship controls.",
            current_evidence="Universe tracking uses local snapshot mode without full historical membership.",
            blocking_reason="PIT/survivorship limitations remain unresolved.",
            next_action="Expand PIT universe data or document explicit accepted research risk.",
        ),
        _gate_row(
            generated_at=generated_at,
            gate_name="execution_friction_gate",
            gate_status="BLOCKED",
            required_condition="Realistic slippage, liquidity, and partial-fill friction model.",
            current_evidence="Validation uses fixed bps cost sensitivity only.",
            blocking_reason="Execution friction model is not paper-realistic.",
            next_action="Add friction-aware simulation before paper-stage review.",
        ),
    ]
    return pd.DataFrame(rows, columns=GATE_COLUMNS)


def build_paper_readiness_report(
    *,
    generated_at: str,
    summary_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    gate_df: pd.DataFrame,
    inputs: dict[str, object],
) -> dict[str, object]:
    evaluated = summary_df.to_dict(orient="records") if not summary_df.empty else []
    rankings = _candidate_rankings(summary_df)
    strongest = rankings[0]["candidate_name"] if rankings else None
    rejected = [
        row["candidate_name"]
        for row in evaluated
        if row.get("readiness_status") in {"REJECTED_FOR_NOW", "BLOCKED_BY_RISK"}
    ]
    blocking = _aggregate_blocking_risks(summary_df, gate_df)
    stress_findings = _stress_test_findings(stress_df)

    paper_gate = gate_df[gate_df["gate_name"] == "paper_trading_gate"].iloc[0].to_dict() if not gate_df.empty else {}
    recommended = (
        "Candidate Portfolio Monitoring Dry-Run Design"
        if paper_gate.get("gate_status") == "WATCH"
        else "Extended OOS + Data Quality Expansion"
    )

    return {
        "generated_at": generated_at,
        "status": "SUCCESS" if not summary_df.empty else "INSUFFICIENT_INPUT",
        "overall_verdict": "CANDIDATES_IDENTIFIED_NOT_PAPER_READY",
        "current_stage": "candidate_portfolio_validation",
        "evaluated_candidates": evaluated,
        "candidate_rankings": rankings,
        "stress_test_findings": stress_findings,
        "paper_readiness_gates": gate_df.to_dict(orient="records") if not gate_df.empty else [],
        "strongest_candidate": strongest,
        "rejected_candidates": rejected,
        "blocking_risks": blocking,
        "minimum_requirements_before_paper": list(MINIMUM_REQUIREMENTS_BEFORE_PAPER),
        "recommended_next_big_step": recommended,
        "do_not_do_next": list(DO_NOT_DO_NEXT),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS)
        + [
            "Paper-readiness output is extended validation only; not paper or live authorization.",
            "PAPER_WATCHLIST means monitoring candidate, not paper-ready approval.",
        ],
        "limitations": list(LIMITATIONS),
    }


def run_paper_readiness_review(
    *,
    inputs: dict[str, object],
    review_config: PaperReadinessReviewConfig,
    generated_at: str | None,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    if _inputs_are_empty(inputs):
        report = build_paper_readiness_report(
            generated_at=generated,
            summary_df=_empty_summary_frame(),
            stress_df=_empty_stress_frame(),
            gate_df=_empty_gate_frame(),
            inputs=inputs,
        )
        report["status"] = "INSUFFICIENT_INPUT"
        return {
            "paper_readiness_summary": _empty_summary_frame(),
            "candidate_stress_test_results": _empty_stress_frame(),
            "paper_readiness_gate": _empty_gate_frame(),
            "paper_readiness_report": report,
        }

    summary_df, stress_rows = build_paper_readiness_summary(inputs, review_config, generated)
    stress_df = pd.DataFrame(stress_rows, columns=STRESS_COLUMNS) if stress_rows else _empty_stress_frame()
    gate_df = build_paper_readiness_gate(summary_df, stress_df, inputs, review_config, generated)
    report = build_paper_readiness_report(
        generated_at=generated,
        summary_df=summary_df,
        stress_df=stress_df,
        gate_df=gate_df,
        inputs=inputs,
    )
    return {
        "paper_readiness_summary": summary_df,
        "candidate_stress_test_results": stress_df,
        "paper_readiness_gate": gate_df,
        "paper_readiness_report": report,
    }


def update_paper_readiness_review(config: ScoringConfig, generated_at: str) -> dict[str, Path]:
    review = config.paper_readiness_review
    if not review.enabled:
        return {}

    output_dir = config.output_dir
    summary_path = output_dir / review.output_summary_file
    stress_path = output_dir / review.output_stress_tests_file
    gate_path = output_dir / review.output_gate_file
    report_path = output_dir / review.output_report_file

    try:
        inputs = load_paper_readiness_inputs(output_dir)
        results = run_paper_readiness_review(
            inputs=inputs,
            review_config=review,
            generated_at=generated_at,
        )
        write_paper_readiness_summary(summary_path, results["paper_readiness_summary"])
        write_stress_test_results(stress_path, results["candidate_stress_test_results"])
        write_paper_readiness_gate(gate_path, results["paper_readiness_gate"])
        write_paper_readiness_report(report_path, results["paper_readiness_report"])
        return {
            "paper_readiness_summary": summary_path,
            "candidate_stress_test_results": stress_path,
            "paper_readiness_gate": gate_path,
            "paper_readiness_report": report_path,
        }
    except Exception as exc:
        error_report = build_paper_readiness_report(
            generated_at=generated_at,
            summary_df=_empty_summary_frame(),
            stress_df=_empty_stress_frame(),
            gate_df=_empty_gate_frame(),
            inputs={},
        )
        error_report["status"] = "ERROR"
        error_report["error_type"] = type(exc).__name__
        error_report["error_message"] = str(exc)
        write_paper_readiness_summary(summary_path, _empty_summary_frame())
        write_stress_test_results(stress_path, _empty_stress_frame())
        write_paper_readiness_gate(gate_path, _empty_gate_frame())
        write_paper_readiness_report(report_path, error_report)
        return {
            "paper_readiness_summary": summary_path,
            "candidate_stress_test_results": stress_path,
            "paper_readiness_gate": gate_path,
            "paper_readiness_report": report_path,
        }


def write_paper_readiness_summary(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_summary_frame()).to_csv(path, index=False)
    return path


def write_stress_test_results(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_stress_frame()).to_csv(path, index=False)
    return path


def write_paper_readiness_gate(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_gate_frame()).to_csv(path, index=False)
    return path


def write_paper_readiness_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
    return path


def _drawdown_stress_row(
    candidate_name: str,
    generated_at: str,
    max_dd: float | None,
    review_config: PaperReadinessReviewConfig,
) -> dict[str, object]:
    if max_dd is None:
        return _stress_row(
            generated_at,
            candidate_name,
            "drawdown_stress",
            "missing",
            "max_drawdown",
            None,
            review_config.max_acceptable_drawdown,
            "fail",
            "Max drawdown metric unavailable.",
        )
    if max_dd <= review_config.caution_drawdown:
        return _stress_row(
            generated_at,
            candidate_name,
            "drawdown_stress",
            "fail",
            "max_drawdown",
            max_dd,
            review_config.caution_drawdown,
            "fail",
            "Drawdown exceeds caution threshold (<= -35%); unacceptable for paper discussion.",
        )
    if max_dd <= review_config.max_acceptable_drawdown:
        return _stress_row(
            generated_at,
            candidate_name,
            "drawdown_stress",
            "warning",
            "max_drawdown",
            max_dd,
            review_config.max_acceptable_drawdown,
            "warning",
            "Drawdown between -35% and -25%; elevated risk remains.",
        )
    return _stress_row(
        generated_at,
        candidate_name,
        "drawdown_stress",
        "pass",
        "max_drawdown",
        max_dd,
        review_config.max_acceptable_drawdown,
        "pass",
        "Drawdown above -25% threshold.",
    )


def _return_preservation_stress_row(
    candidate_name: str,
    generated_at: str,
    controlled_return: float | None,
    no_filter_return: float | None,
) -> dict[str, object]:
    if controlled_return is None or no_filter_return is None or no_filter_return <= 0:
        return _stress_row(
            generated_at,
            candidate_name,
            "return_preservation",
            "missing",
            "return_preservation_ratio",
            None,
            0.5,
            "caution",
            "Cannot compare risk-controlled return to no_filter baseline.",
        )
    ratio = controlled_return / no_filter_return
    if ratio < 0.5:
        return _stress_row(
            generated_at,
            candidate_name,
            "return_preservation",
            "return_killed_by_filter",
            "return_preservation_ratio",
            ratio,
            0.5,
            "fail",
            "Risk control preserves less than 50% of no_filter total return.",
        )
    return _stress_row(
        generated_at,
        candidate_name,
        "return_preservation",
        "pass",
        "return_preservation_ratio",
        ratio,
        0.5,
        "pass",
        "Risk control preserves at least 50% of no_filter total return.",
    )


def _oos_sufficiency_stress_row(
    candidate_name: str,
    generated_at: str,
    oos_count: int,
    min_required: int,
) -> dict[str, object]:
    if oos_count >= min_required:
        return _stress_row(
            generated_at,
            candidate_name,
            "oos_sufficiency",
            "pass",
            "completed_basket_count",
            oos_count,
            min_required,
            "pass",
            "OOS completed basket count meets paper minimum.",
        )
    if oos_count >= 12:
        return _stress_row(
            generated_at,
            candidate_name,
            "oos_sufficiency",
            "caution",
            "completed_basket_count",
            oos_count,
            min_required,
            "caution",
            "OOS sample is small (12-23); paper-readiness remains blocked.",
        )
    return _stress_row(
        generated_at,
        candidate_name,
        "oos_sufficiency",
        "fail",
        "completed_basket_count",
        oos_count,
        min_required,
        "fail",
        "OOS completed basket count below 12; insufficient for paper validation.",
    )


def _yearly_consistency_stress_rows(
    candidate_name: str,
    generated_at: str,
    yearly_df: pd.DataFrame,
    model: str,
    horizon: int,
    top_n: int,
    cost_bps: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if yearly_df.empty:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "yearly_consistency",
                "missing",
                "yearly_positive_rate",
                None,
                0.5,
                "caution",
                "Yearly robustness data unavailable.",
            )
        )
        return rows

    subset = yearly_df[
        (yearly_df["ranking_model"] == model)
        & (yearly_df["horizon_days"] == horizon)
        & (yearly_df["top_n"] == top_n)
        & (yearly_df["cost_bps"] == cost_bps)
    ]
    if subset.empty:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "yearly_consistency",
                "missing",
                "yearly_positive_rate",
                None,
                0.5,
                "caution",
                "No yearly rows for this configuration.",
            )
        )
        return rows

    positive_rate = float(
        pd.to_numeric(subset["average_excess_return_after_cost"], errors="coerce").gt(0).mean()
    )
    weak_years = subset[
        pd.to_numeric(subset["average_excess_return_after_cost"], errors="coerce") <= 0
    ]["year"].astype(str).tolist()
    note = f"Weak or negative years: {', '.join(weak_years) if weak_years else 'none observed'}."
    year_2022 = subset[subset["year"] == 2022]
    if not year_2022.empty:
        val_2022 = _float_or_none(year_2022.iloc[0].get("average_excess_return_after_cost"))
        if val_2022 is not None and val_2022 <= 0:
            note += " 2022 weakness noted as historical stress period."

    outcome = "pass" if positive_rate >= 0.67 and not weak_years else "caution"
    if len(weak_years) >= 2:
        outcome = "warning"
    rows.append(
        _stress_row(
            generated_at,
            candidate_name,
            "yearly_consistency",
            outcome,
            "yearly_positive_rate",
            positive_rate,
            0.67,
            outcome,
            note,
        )
    )
    return rows


def _regime_stress_rows(
    candidate_name: str,
    generated_at: str,
    regime_df: pd.DataFrame,
    model: str,
    horizon: int,
    top_n: int,
    cost_bps: int,
    oos_excess: float | None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if regime_df.empty:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "regime_stress",
                "missing",
                "benchmark_negative_excess",
                None,
                0.0,
                "caution",
                "Regime diagnostics unavailable.",
            )
        )
        return rows

    base = regime_df[
        (regime_df["ranking_model"] == model)
        & (regime_df["horizon_days"] == horizon)
        & (regime_df["top_n"] == top_n)
        & (regime_df["cost_bps"] == cost_bps)
    ]
    negative = base[base["regime_name"] == "benchmark_60d_return_negative"]
    high_vol = base[base["regime_name"] == "high_volatility"]
    neg_excess = _float_or_none(
        negative.iloc[0].get("average_excess_return_after_cost") if not negative.empty else None
    )
    high_vol_rate = _float_or_none(
        high_vol.iloc[0].get("positive_excess_basket_rate") if not high_vol.empty else None
    )

    if neg_excess is not None and neg_excess <= 0:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "regime_stress",
                "warning",
                "benchmark_negative_excess",
                neg_excess,
                0.0,
                "warning",
                "Benchmark negative regime shows non-positive excess after cost.",
            )
        )
    else:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "regime_stress",
                "pass",
                "benchmark_negative_excess",
                neg_excess,
                0.0,
                "pass",
                "Benchmark negative regime excess remains non-negative in available sample.",
            )
        )

    if high_vol_rate is not None and high_vol_rate < 0.5:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "regime_stress",
                "warning",
                "high_vol_positive_rate",
                high_vol_rate,
                0.5,
                "warning",
                "High volatility regime shows weak positive excess basket rate.",
            )
        )
    elif oos_excess is not None and oos_excess > 0:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "regime_stress",
                "pass",
                "high_vol_positive_rate",
                high_vol_rate,
                0.5,
                "pass",
                "High volatility regime diagnostics acceptable or unavailable.",
            )
        )
    return rows


def _sector_concentration_stress_rows(
    candidate_name: str,
    generated_at: str,
    sector_df: pd.DataFrame,
    model: str,
    horizon: int,
    top_n: int,
    max_share: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if sector_df.empty:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "sector_concentration",
                "missing",
                "max_sector_share",
                None,
                max_share,
                "caution",
                "Sector concentration data unavailable.",
            )
        )
        return rows

    subset = sector_df[
        (sector_df["ranking_model"] == model)
        & (sector_df["horizon_days"] == horizon)
        & (sector_df["top_n"] == top_n)
    ]
    if subset.empty:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "sector_concentration",
                "missing",
                "max_sector_share",
                None,
                max_share,
                "caution",
                "No sector rows for this configuration.",
            )
        )
        return rows

    subset = subset.copy()
    subset["selection_share"] = pd.to_numeric(subset["selection_share"], errors="coerce")
    max_row = subset.sort_values("selection_share", ascending=False).iloc[0]
    max_sector_share = _float_or_none(max_row.get("selection_share"))
    sector_name = str(max_row.get("sector", "unknown"))
    unknown_share = _float_or_none(
        subset.loc[subset["sector"].astype(str).str.lower() == "unknown", "selection_share"].sum()
    )

    if max_sector_share is not None and max_sector_share > max_share:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "sector_concentration",
                "warning",
                "max_sector_share",
                max_sector_share,
                max_share,
                "warning",
                f"Single sector share elevated: {sector_name}={max_sector_share:.2f}.",
            )
        )
    else:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "sector_concentration",
                "pass",
                "max_sector_share",
                max_sector_share,
                max_share,
                "pass",
                "No single sector exceeds concentration threshold.",
            )
        )

    if unknown_share is not None and unknown_share >= 0.20:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "sector_concentration",
                "mapping_limitation",
                "unknown_sector_share",
                unknown_share,
                0.20,
                "caution",
                "Unknown sector share is high; mapping limitation affects concentration review.",
            )
        )
    return rows


def _turnover_cost_stress_rows(
    candidate_name: str,
    generated_at: str,
    rule: str,
    turnover: float | None,
    no_filter_turnover: float | None,
    cost_bps: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if turnover is None:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "turnover_cost_stress",
                "missing",
                "average_turnover",
                None,
                0.8,
                "caution",
                "Turnover metric unavailable.",
            )
        )
        return rows

    if turnover >= 0.8:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "turnover_cost_stress",
                "warning",
                "average_turnover",
                turnover,
                0.8,
                "warning",
                f"High turnover ({turnover:.2f}) increases cost sensitivity at {cost_bps} bps.",
            )
        )
    else:
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "turnover_cost_stress",
                "pass",
                "average_turnover",
                turnover,
                0.8,
                "pass",
                "Turnover within moderate range for fixed bps friction model.",
            )
        )

    if rule.startswith("keep_existing") and no_filter_turnover is not None:
        reduction = no_filter_turnover - turnover
        outcome = "pass" if reduction > 0 else "caution"
        rows.append(
            _stress_row(
                generated_at,
                candidate_name,
                "turnover_cost_stress",
                outcome,
                "turnover_reduction_vs_no_filter",
                reduction,
                0.0,
                outcome,
                (
                    "keep_existing rule reduces turnover versus no_filter."
                    if reduction > 0
                    else "keep_existing rule did not materially reduce turnover."
                ),
            )
        )
    return rows


def _exposure_realism_stress_row(
    candidate_name: str,
    generated_at: str,
    exposure: float | None,
    max_dd: float | None,
) -> dict[str, object]:
    if exposure is None:
        return _stress_row(
            generated_at,
            candidate_name,
            "exposure_realism",
            "missing",
            "average_exposure",
            None,
            0.3,
            "caution",
            "Average exposure unavailable.",
        )
    if exposure < 0.30:
        return _stress_row(
            generated_at,
            candidate_name,
            "exposure_realism",
            "warning",
            "average_exposure",
            exposure,
            0.30,
            "warning",
            "Low average exposure may make return comparisons misleading.",
        )
    if exposure > 0.95 and max_dd is not None and max_dd <= -0.30:
        return _stress_row(
            generated_at,
            candidate_name,
            "exposure_realism",
            "warning",
            "average_exposure",
            exposure,
            0.95,
            "warning",
            "High exposure combined with elevated drawdown increases risk.",
        )
    return _stress_row(
        generated_at,
        candidate_name,
        "exposure_realism",
        "pass",
        "average_exposure",
        exposure,
        0.30,
        "pass",
        "Exposure level appears realistic for return/drawdown interpretation.",
    )


def _stress_row(
    generated_at: str,
    candidate_name: str,
    stress_test_name: str,
    stress_test_result: str,
    metric_name: str,
    metric_value: object,
    threshold_value: object,
    pass_fail: str,
    diagnostic_note: str,
) -> dict[str, object]:
    return {
        "generated_at": generated_at,
        "candidate_name": candidate_name,
        "stress_test_name": stress_test_name,
        "stress_test_result": stress_test_result,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "threshold_value": threshold_value,
        "pass_fail": pass_fail,
        "diagnostic_note": diagnostic_note,
    }


def _gate_row(
    *,
    generated_at: str,
    gate_name: str,
    gate_status: str,
    required_condition: str,
    current_evidence: str,
    blocking_reason: str,
    next_action: str,
) -> dict[str, object]:
    return {
        "generated_at": generated_at,
        "gate_name": gate_name,
        "gate_status": gate_status,
        "required_condition": required_condition,
        "current_evidence": current_evidence,
        "blocking_reason": blocking_reason,
        "next_action": next_action,
    }


def _blocking_risks_from_stress(
    stress_rows: list[dict[str, object]],
    review_config: PaperReadinessReviewConfig,
) -> list[str]:
    risks: list[str] = []
    for row in stress_rows:
        if row.get("stress_test_name") == "drawdown_stress" and row.get("pass_fail") == "fail":
            risks.append("SEVERE_DRAWDOWN")
        if row.get("stress_test_result") == "return_killed_by_filter":
            risks.append("RETURN_KILLED_BY_FILTER")
        if row.get("stress_test_name") == "oos_sufficiency" and row.get("pass_fail") in {"fail", "caution"}:
            risks.append("INSUFFICIENT_OOS")
        if row.get("stress_test_name") == "sector_concentration" and row.get("pass_fail") == "warning":
            risks.append("SECTOR_CONCENTRATION")
        if row.get("stress_test_result") == "mapping_limitation":
            risks.append("SECTOR_MAPPING_LIMIT")
    if "INSUFFICIENT_OOS" not in risks:
        risks.append("INSUFFICIENT_OOS")
    dd_rows = [row for row in stress_rows if row.get("stress_test_name") == "drawdown_stress"]
    if dd_rows and dd_rows[0].get("pass_fail") in {"warning", "fail"}:
        risks.append("DRAWDOWN_ELEVATED")
    if not risks:
        risks.append("VALIDATION_GAPS")
    return list(dict.fromkeys(risks))


def _required_before_paper(blocking_risks: list[str]) -> list[str]:
    required: list[str] = []
    if "INSUFFICIENT_OOS" in blocking_risks:
        required.append("Expand OOS to 24+ completed rebalance baskets")
    if "SEVERE_DRAWDOWN" in blocking_risks or "DRAWDOWN_ELEVATED" in blocking_risks:
        required.append("Define drawdown governance and de-risking rules")
    if "SECTOR_CONCENTRATION" in blocking_risks or "SECTOR_MAPPING_LIMIT" in blocking_risks:
        required.append("Improve sector mapping and concentration controls")
    if "RETURN_KILLED_BY_FILTER" in blocking_risks:
        required.append("Re-evaluate risk-control return trade-off")
    if not required:
        required.append("Complete extended OOS and friction-aware dry-run design")
    return required


def _metrics_from_portfolio_row(row: pd.Series | None) -> dict[str, object]:
    if row is None:
        return {
            "total_return": pd.NA,
            "excess_total_return": pd.NA,
            "max_drawdown": pd.NA,
            "return_to_drawdown_ratio": pd.NA,
            "positive_period_rate": pd.NA,
            "average_turnover": pd.NA,
            "average_exposure": pd.NA,
            "oos_result": pd.NA,
        }
    return {
        "total_return": row.get("total_return", pd.NA),
        "excess_total_return": row.get("excess_total_return", pd.NA),
        "max_drawdown": row.get("max_drawdown", pd.NA),
        "return_to_drawdown_ratio": row.get("return_to_drawdown_ratio", pd.NA),
        "positive_period_rate": row.get("positive_period_rate", pd.NA),
        "average_turnover": row.get("average_turnover", pd.NA),
        "average_exposure": row.get("average_exposure", pd.NA),
        "oos_result": pd.NA,
    }


def _lookup_oos_row(
    oos_df: pd.DataFrame,
    model: str,
    horizon: int,
    top_n: int,
    cost_bps: int,
) -> pd.Series | None:
    if oos_df.empty:
        return None
    subset = oos_df[
        (oos_df["ranking_model"] == model)
        & (oos_df["split_name"] == "out_of_sample")
        & (oos_df["horizon_days"] == horizon)
        & (oos_df["top_n"] == top_n)
        & (oos_df["cost_bps"] == cost_bps)
    ]
    if subset.empty:
        return None
    return subset.iloc[0]


def _yearly_consistency_score(
    yearly_df: pd.DataFrame,
    model: str,
    horizon: int,
    top_n: int,
    cost_bps: int,
) -> float | None:
    if yearly_df.empty:
        return None
    subset = yearly_df[
        (yearly_df["ranking_model"] == model)
        & (yearly_df["horizon_days"] == horizon)
        & (yearly_df["top_n"] == top_n)
        & (yearly_df["cost_bps"] == cost_bps)
    ]
    if subset.empty:
        return None
    return round(
        float(pd.to_numeric(subset["average_excess_return_after_cost"], errors="coerce").gt(0).mean()),
        4,
    )


def _regime_consistency_score(
    regime_df: pd.DataFrame,
    model: str,
    horizon: int,
    top_n: int,
    cost_bps: int,
) -> float | None:
    if regime_df.empty:
        return None
    subset = regime_df[
        (regime_df["ranking_model"] == model)
        & (regime_df["horizon_days"] == horizon)
        & (regime_df["top_n"] == top_n)
        & (regime_df["cost_bps"] == cost_bps)
    ]
    if subset.empty:
        return None
    return round(
        float(
            pd.to_numeric(subset["average_excess_return_after_cost"], errors="coerce")
            .fillna(-1.0)
            .gt(0)
            .mean()
        ),
        4,
    )


def _sector_concentration_label(
    sector_df: pd.DataFrame,
    model: str,
    horizon: int,
    top_n: int,
    max_share: float,
) -> str:
    if sector_df.empty:
        return "UNKNOWN"
    subset = sector_df[
        (sector_df["ranking_model"] == model)
        & (sector_df["horizon_days"] == horizon)
        & (sector_df["top_n"] == top_n)
    ]
    if subset.empty:
        return "UNKNOWN"
    subset = subset.copy()
    subset["selection_share"] = pd.to_numeric(subset["selection_share"], errors="coerce")
    max_share_val = float(subset["selection_share"].max())
    unknown = float(
        subset.loc[subset["sector"].astype(str).str.lower() == "unknown", "selection_share"].sum()
    )
    if max_share_val > max_share:
        return "HIGH"
    if unknown >= 0.20:
        return "MAPPING_LIMITED"
    return "MODERATE"


def _candidate_rankings(summary_df: pd.DataFrame) -> list[dict[str, object]]:
    if summary_df.empty:
        return []
    frame = summary_df.copy()
    frame["_score"] = pd.to_numeric(frame["readiness_score"], errors="coerce")
    frame = frame.sort_values("_score", ascending=False, kind="mergesort")
    rankings: list[dict[str, object]] = []
    for rank, (_, row) in enumerate(frame.iterrows(), start=1):
        rankings.append(
            {
                "rank": rank,
                "candidate_name": row["candidate_name"],
                "readiness_status": row["readiness_status"],
                "readiness_score": row["readiness_score"],
            }
        )
    return rankings


def _aggregate_blocking_risks(summary_df: pd.DataFrame, gate_df: pd.DataFrame) -> list[str]:
    risks: list[str] = []
    if not summary_df.empty:
        for item in summary_df["blocking_risks"].dropna().astype(str):
            risks.extend(part.strip() for part in item.split(";") if part.strip())
    if not gate_df.empty:
        blocked = gate_df[gate_df["gate_status"] == "BLOCKED"]["gate_name"].astype(str).tolist()
        risks.extend(blocked)
    return list(dict.fromkeys(risks))


def _stress_test_findings(stress_df: pd.DataFrame) -> list[str]:
    if stress_df.empty:
        return ["No stress test evidence loaded."]
    findings: list[str] = []
    for outcome in ("fail", "warning", "caution"):
        subset = stress_df[stress_df["pass_fail"] == outcome]
        if subset.empty:
            continue
        row = subset.iloc[0]
        findings.append(
            f"{outcome.upper()}: {row['candidate_name']} {row['stress_test_name']} — {row['diagnostic_note']}"
        )
    pass_count = int((stress_df["pass_fail"] == "pass").sum())
    findings.append(f"Stress tests passed: {pass_count}/{len(stress_df)}.")
    return findings


def _candidate_spec_index() -> dict[str, dict[str, object]]:
    index: dict[str, dict[str, object]] = {}
    for spec in DEFAULT_CANDIDATE_SPECS:
        index[str(spec["candidate_name"])] = dict(spec)
        alias = (
            f"{spec['ranking_model']}__{spec['risk_control_rule']}__"
            f"{spec['horizon_days']}d_top{spec['top_n']}_{spec['cost_bps']}bps"
        )
        index[alias] = dict(spec)
        index[alias.replace("__", "_")] = dict(spec)
    return index


def _parse_candidate_config_name(name: str) -> dict[str, object] | None:
    match = re.match(
        r"^(?P<model>.+)__(?P<rule>.+)__(?P<horizon>\d+)d_top(?P<top_n>\d+)_(?P<cost>\d+)bps$",
        name,
    )
    if not match:
        return None
    model = match.group("model")
    rule = match.group("rule")
    horizon = int(match.group("horizon"))
    top_n = int(match.group("top_n"))
    cost = int(match.group("cost"))
    candidate_name = f"{model}_{rule}_{horizon}d_top{top_n}_{cost}bps"
    return {
        "candidate_name": candidate_name,
        "ranking_model": model,
        "risk_control_rule": rule,
        "horizon_days": horizon,
        "top_n": top_n,
        "cost_bps": cost,
    }


def _as_dataframe(value: object) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    return pd.DataFrame()


def _float_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _inputs_are_empty(inputs: dict[str, object]) -> bool:
    for value in inputs.values():
        if isinstance(value, pd.DataFrame) and not value.empty:
            return False
        if isinstance(value, dict) and value:
            return False
    return True


def _empty_summary_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SUMMARY_COLUMNS)


def _empty_stress_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=STRESS_COLUMNS)


def _empty_gate_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=GATE_COLUMNS)


def _sanitize_report_extended(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _sanitize_report_extended(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_report_extended(item) for item in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return _sanitize_report(value)
