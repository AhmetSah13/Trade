from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import DecisionGateReviewConfig, ScoringConfig
from .score_return_validation import INTERPRETATION_GUARDRAILS, _sanitize_report

DECISION_VALUES = frozenset(
    {
        "APPROVED_FOR_PRODUCTION",
        "CANDIDATE_FOR_FURTHER_VALIDATION",
        "REJECTED_FOR_NOW",
        "BLOCKED_BY_INSUFFICIENT_EVIDENCE",
        "MONITOR_ONLY",
    }
)

SUMMARY_COLUMNS = [
    "generated_at",
    "decision_area",
    "decision",
    "confidence_level",
    "evidence_summary",
    "blocking_risks",
    "required_next_validation",
]

CANDIDATE_COLUMNS = [
    "generated_at",
    "candidate_name",
    "ranking_model",
    "risk_control_rule",
    "horizon_days",
    "top_n",
    "cost_bps",
    "evidence_level",
    "total_return",
    "excess_total_return",
    "max_drawdown",
    "return_to_drawdown_ratio",
    "positive_period_rate",
    "average_turnover",
    "average_exposure",
    "train_dev_result",
    "oos_result",
    "regime_notes",
    "sector_concentration_notes",
    "blocking_risks",
    "decision_status",
]

REJECTED_COLUMNS = [
    "generated_at",
    "configuration_name",
    "reason",
    "evidence",
    "rejection_type",
    "revisit_condition",
]

PREDEFINED_CANDIDATES: tuple[dict[str, object], ...] = (
    {
        "candidate_name": "liquidity_heavy_no_filter_60d_top5_50bps",
        "ranking_model": "liquidity_heavy",
        "risk_control_rule": "no_filter",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
    {
        "candidate_name": "liquidity_heavy_combined_regime_filter_60d_top5_50bps",
        "ranking_model": "liquidity_heavy",
        "risk_control_rule": "combined_regime_filter",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
    {
        "candidate_name": "liquidity_heavy_half_exposure_negative_benchmark_60d_top5_50bps",
        "ranking_model": "liquidity_heavy",
        "risk_control_rule": "half_exposure_negative_benchmark_60d",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
    {
        "candidate_name": "liquidity_heavy_keep_existing_if_still_top_20_60d_top5_50bps",
        "ranking_model": "liquidity_heavy",
        "risk_control_rule": "keep_existing_if_still_top_20",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
    {
        "candidate_name": "no_risk_no_pullback_combined_regime_filter_60d_top5_50bps",
        "ranking_model": "no_risk_no_pullback",
        "risk_control_rule": "combined_regime_filter",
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
    {
        "candidate_name": "momentum_trend_liquidity_equal_keep_existing_if_still_top_10_60d_top5_50bps",
        "ranking_model": "momentum_trend_liquidity_equal",
        "risk_control_rule": "keep_existing_if_still_top_10",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
    {
        "candidate_name": "production_final_score_no_filter_60d_top5_50bps",
        "ranking_model": "production_final_score",
        "risk_control_rule": "no_filter",
        "horizon_days": 60,
        "top_n": 5,
        "cost_bps": 50,
    },
)

DO_NOT_DO_NEXT = [
    "Do not replace production final_score without expanded out-of-sample and drawdown governance review.",
    "Do not use Candidate label as a primary investment selector.",
    "Do not move to paper trading or live execution from validation outputs alone.",
    "Do not promote liquidity_heavy no_filter as production-ready due to high drawdown.",
    "Do not treat ranking-first validation as broker-ready execution approval.",
]

LIMITATIONS = [
    "Decision gate synthesis aggregates historical validation outputs; it does not execute trades.",
    "Out-of-sample windows remain small relative to full strategy lifecycle questions.",
    "Sector mapping gaps and simplified cost assumptions remain in upstream evidence.",
    "This report is a research governance checkpoint, not a deployment authorization.",
]


def load_validation_inputs(output_dir: Path) -> dict[str, object]:
    files = {
        "score_return_validation_report": "score_return_validation_report.json",
        "historical_score_replay_report": "historical_score_replay_report.json",
        "factor_return_diagnostics": "factor_return_diagnostics.csv",
        "label_failure_diagnostics": "label_failure_diagnostics.csv",
        "horizon_diagnostics": "horizon_diagnostics.csv",
        "score_diagnostics_report": "score_diagnostics_report.json",
        "ranking_strategy_validation_summary": "ranking_strategy_validation_summary.csv",
        "ranking_strategy_report": "ranking_strategy_report.json",
        "ranking_robustness_yearly": "ranking_robustness_yearly.csv",
        "ranking_robustness_oos": "ranking_robustness_oos.csv",
        "ranking_robustness_regime": "ranking_robustness_regime.csv",
        "ranking_robustness_sector": "ranking_robustness_sector.csv",
        "ranking_robustness_report": "ranking_robustness_report.json",
        "ranking_portfolio_summary": "ranking_portfolio_summary.csv",
        "ranking_portfolio_report": "ranking_portfolio_report.json",
        "risk_controlled_portfolio_summary": "risk_controlled_portfolio_summary.csv",
        "risk_controlled_portfolio_report": "risk_controlled_portfolio_report.json",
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


def lookup_portfolio_row(
    summary_df: pd.DataFrame,
    *,
    ranking_model: str,
    risk_control_rule: str,
    horizon_days: int,
    top_n: int,
    cost_bps: int,
) -> pd.Series | None:
    if summary_df is None or summary_df.empty:
        return None
    if "risk_control_rule" in summary_df.columns:
        subset = summary_df[
            (summary_df["ranking_model"] == ranking_model)
            & (summary_df["risk_control_rule"] == risk_control_rule)
            & (summary_df["horizon_days"] == horizon_days)
            & (summary_df["top_n"] == top_n)
            & (summary_df["cost_bps"] == cost_bps)
        ]
    else:
        subset = summary_df[
            (summary_df["ranking_model"] == ranking_model)
            & (summary_df["horizon_days"] == horizon_days)
            & (summary_df["top_n"] == top_n)
            & (summary_df["cost_bps"] == cost_bps)
        ]
    if subset.empty:
        return None
    return subset.iloc[0]


def lookup_oos_split(
    oos_df: pd.DataFrame,
    *,
    ranking_model: str,
    split_name: str,
    horizon_days: int = 60,
    top_n: int = 5,
    cost_bps: int = 50,
) -> float | None:
    if oos_df is None or oos_df.empty:
        return None
    subset = oos_df[
        (oos_df["ranking_model"] == ranking_model)
        & (oos_df["split_name"] == split_name)
        & (oos_df["horizon_days"] == horizon_days)
        & (oos_df["top_n"] == top_n)
        & (oos_df["cost_bps"] == cost_bps)
    ]
    if subset.empty:
        return None
    value = pd.to_numeric(subset.iloc[0].get("average_excess_return_after_cost"), errors="coerce")
    return None if pd.isna(value) else float(value)


def evidence_level_from_metrics(
    *,
    excess_total_return: float | None,
    max_drawdown: float | None,
    return_to_drawdown_ratio: float | None,
    oos_result: float | None,
    blocking_risks: list[str],
) -> str:
    excess = _float_or_none(excess_total_return)
    max_dd = _float_or_none(max_drawdown)
    rdd = _float_or_none(return_to_drawdown_ratio)
    if not blocking_risks and excess is not None and excess > 0:
        if (
            max_dd is not None
            and max_dd > -0.25
            and rdd is not None
            and rdd >= 80
            and oos_result is not None
            and oos_result > 0
        ):
            return "HIGH"
    if excess is not None and excess > 0 and oos_result is not None and oos_result > 0:
        return "MEDIUM"
    if excess is not None and excess > 0:
        return "LOW"
    return "INSUFFICIENT"


def decision_status_for_configuration(
    *,
    ranking_model: str,
    risk_control_rule: str,
    max_drawdown: float | None,
    excess_total_return: float | None,
    oos_result: float | None,
    blocking_risks: list[str],
) -> str:
    excess = _float_or_none(excess_total_return)
    max_dd = _float_or_none(max_drawdown)
    if ranking_model == "production_final_score":
        return "REJECTED_FOR_NOW"
    if "HIGH_DRAWDOWN" in blocking_risks and risk_control_rule == "no_filter":
        return "CANDIDATE_FOR_FURTHER_VALIDATION"
    if blocking_risks and excess is not None and excess <= 0:
        return "REJECTED_FOR_NOW"
    if oos_result is not None and oos_result <= 0:
        return "CANDIDATE_FOR_FURTHER_VALIDATION"
    if max_dd is not None and max_dd <= -0.40:
        return "CANDIDATE_FOR_FURTHER_VALIDATION"
    return "CANDIDATE_FOR_FURTHER_VALIDATION"


def build_candidate_configurations(
    inputs: dict[str, object],
    generated_at: str,
) -> pd.DataFrame:
    risk_summary = inputs.get("risk_controlled_portfolio_summary")
    if not isinstance(risk_summary, pd.DataFrame):
        risk_summary = pd.DataFrame()
    portfolio_summary = inputs.get("ranking_portfolio_summary")
    if not isinstance(portfolio_summary, pd.DataFrame):
        portfolio_summary = pd.DataFrame()
    oos_df = inputs.get("ranking_robustness_oos")
    if not isinstance(oos_df, pd.DataFrame):
        oos_df = pd.DataFrame()
    robustness_report = inputs.get("ranking_robustness_report")
    if not isinstance(robustness_report, dict):
        robustness_report = {}

    rows: list[dict[str, object]] = []
    for spec in PREDEFINED_CANDIDATES:
        row = lookup_portfolio_row(
            risk_summary,
            ranking_model=str(spec["ranking_model"]),
            risk_control_rule=str(spec["risk_control_rule"]),
            horizon_days=int(spec["horizon_days"]),
            top_n=int(spec["top_n"]),
            cost_bps=int(spec["cost_bps"]),
        )
        if row is None and spec["risk_control_rule"] == "no_filter":
            row = lookup_portfolio_row(
                portfolio_summary,
                ranking_model=str(spec["ranking_model"]),
                risk_control_rule="no_filter",
                horizon_days=int(spec["horizon_days"]),
                top_n=int(spec["top_n"]),
                cost_bps=int(spec["cost_bps"]),
            )
        metrics = _metrics_from_row(row)
        train_dev = lookup_oos_split(
            oos_df,
            ranking_model=str(spec["ranking_model"]),
            split_name="train_dev",
            horizon_days=int(spec["horizon_days"]),
            top_n=int(spec["top_n"]),
            cost_bps=int(spec["cost_bps"]),
        )
        oos_result = lookup_oos_split(
            oos_df,
            ranking_model=str(spec["ranking_model"]),
            split_name="out_of_sample",
            horizon_days=int(spec["horizon_days"]),
            top_n=int(spec["top_n"]),
            cost_bps=int(spec["cost_bps"]),
        )
        blocking = _blocking_risks_for_config(
            ranking_model=str(spec["ranking_model"]),
            risk_control_rule=str(spec["risk_control_rule"]),
            max_drawdown=metrics["max_drawdown"],
            oos_result=oos_result,
            robustness_report=robustness_report,
        )
        evidence_level = evidence_level_from_metrics(
            excess_total_return=metrics["excess_total_return"],
            max_drawdown=metrics["max_drawdown"],
            return_to_drawdown_ratio=metrics["return_to_drawdown_ratio"],
            oos_result=oos_result,
            blocking_risks=blocking,
        )
        decision_status = decision_status_for_configuration(
            ranking_model=str(spec["ranking_model"]),
            risk_control_rule=str(spec["risk_control_rule"]),
            max_drawdown=metrics["max_drawdown"],
            excess_total_return=metrics["excess_total_return"],
            oos_result=oos_result,
            blocking_risks=blocking,
        )
        rows.append(
            {
                "generated_at": generated_at,
                "candidate_name": spec["candidate_name"],
                "ranking_model": spec["ranking_model"],
                "risk_control_rule": spec["risk_control_rule"],
                "horizon_days": spec["horizon_days"],
                "top_n": spec["top_n"],
                "cost_bps": spec["cost_bps"],
                "evidence_level": evidence_level,
                **metrics,
                "train_dev_result": train_dev,
                "oos_result": oos_result,
                "regime_notes": _regime_note(str(spec["ranking_model"]), robustness_report),
                "sector_concentration_notes": _sector_note(str(spec["ranking_model"]), robustness_report),
                "blocking_risks": "; ".join(blocking) if blocking else "",
                "decision_status": decision_status,
            }
        )
    if not rows:
        return _empty_candidate_frame()
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


def build_decision_summary(
    inputs: dict[str, object],
    candidates_df: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    score_diag = inputs.get("score_diagnostics_report") or {}
    robustness = inputs.get("ranking_robustness_report") or {}
    portfolio_report = inputs.get("ranking_portfolio_report") or {}
    risk_report = inputs.get("risk_controlled_portfolio_report") or {}

    rows = [
        _decision_row(
            generated_at=generated_at,
            decision_area="production_final_score_change",
            decision="BLOCKED_BY_INSUFFICIENT_EVIDENCE",
            confidence_level="HIGH",
            evidence_summary=_production_score_evidence(score_diag, robustness, portfolio_report),
            blocking_risks="Small OOS sample; high drawdown in ranking-first paths; production change needs broader governance.",
            required_next_validation="Expand OOS window and complete drawdown/risk policy review before any scoring formula change.",
        ),
        _decision_row(
            generated_at=generated_at,
            decision_area="candidate_label_as_selector",
            decision="REJECTED_FOR_NOW",
            confidence_level="HIGH",
            evidence_summary=_label_selector_evidence(score_diag),
            blocking_risks="Candidate label underperforms Avoid at 20d/60d horizons in diagnostics.",
            required_next_validation="Redesign label thresholds only after separate label validation cycle; not for investment selection now.",
        ),
        _decision_row(
            generated_at=generated_at,
            decision_area="ranking_first_strategy",
            decision="CANDIDATE_FOR_FURTHER_VALIDATION",
            confidence_level="MEDIUM",
            evidence_summary=_ranking_first_evidence(robustness, portfolio_report),
            blocking_risks="OOS sample small; drawdown remains material without risk controls.",
            required_next_validation="Continue ranking-first research with risk-controlled portfolio rules and larger OOS sample.",
        ),
        _decision_row(
            generated_at=generated_at,
            decision_area="liquidity_heavy_candidate",
            decision="CANDIDATE_FOR_FURTHER_VALIDATION",
            confidence_level="MEDIUM",
            evidence_summary=_model_candidate_evidence(candidates_df, "liquidity_heavy"),
            blocking_risks="no_filter path carries high drawdown; not portable without risk controls.",
            required_next_validation="Prioritize combined_regime_filter or turnover-aware variants in next validation cycle.",
        ),
        _decision_row(
            generated_at=generated_at,
            decision_area="no_risk_no_pullback_candidate",
            decision="CANDIDATE_FOR_FURTHER_VALIDATION",
            confidence_level="MEDIUM",
            evidence_summary=_model_candidate_evidence(candidates_df, "no_risk_no_pullback"),
            blocking_risks="Return lower than liquidity_heavy; sector mapping gaps remain.",
            required_next_validation="Compare risk-adjusted paths against liquidity_heavy with expanded OOS evidence.",
        ),
        _decision_row(
            generated_at=generated_at,
            decision_area="momentum_trend_liquidity_equal_candidate",
            decision="CANDIDATE_FOR_FURTHER_VALIDATION",
            confidence_level="MEDIUM",
            evidence_summary=_model_candidate_evidence(candidates_df, "momentum_trend_liquidity_equal"),
            blocking_risks="Sector concentration unknown-share risk in robustness outputs.",
            required_next_validation="Validate keep_existing_if_still_top_10 path with improved sector mapping.",
        ),
        _decision_row(
            generated_at=generated_at,
            decision_area="live_or_paper_readiness",
            decision="BLOCKED_BY_INSUFFICIENT_EVIDENCE",
            confidence_level="HIGH",
            evidence_summary="Validation chain is research-complete but execution, broker, and expanded OOS gates are not satisfied.",
            blocking_risks="No broker/execution layer; small OOS; drawdown and PIT/survivorship limitations remain.",
            required_next_validation="Do not start paper/live until governance, execution simulation, and OOS expansion are complete.",
        ),
        _decision_row(
            generated_at=generated_at,
            decision_area="risk_control_readiness",
            decision="CANDIDATE_FOR_FURTHER_VALIDATION",
            confidence_level="MEDIUM",
            evidence_summary=_risk_control_evidence(risk_report),
            blocking_risks="Risk controls can reduce drawdown but often reduce return; not production-ready alone.",
            required_next_validation="Select 1-2 risk-control configurations for extended OOS and stress review.",
        ),
    ]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def build_rejected_configurations(
    candidates_df: pd.DataFrame,
    inputs: dict[str, object],
    generated_at: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    score_diag = inputs.get("score_diagnostics_report") or {}
    if isinstance(score_diag, dict):
        rows.append(
            {
                "generated_at": generated_at,
                "configuration_name": "candidate_label_as_investment_selector",
                "reason": "Candidate label trails Avoid at longer horizons in diagnostics.",
                "evidence": _label_selector_evidence(score_diag),
                "rejection_type": "LABEL_FAILURE",
                "revisit_condition": "Re-evaluate only after dedicated label validation with revised thresholds.",
            }
        )
    if not candidates_df.empty:
        for _, row in candidates_df.iterrows():
            if str(row["ranking_model"]) == "production_final_score":
                rows.append(
                    {
                        "generated_at": generated_at,
                        "configuration_name": str(row["candidate_name"]),
                        "reason": "Production baseline remains weaker than ranking-first alternatives on excess and robustness.",
                        "evidence": f"excess_total_return={row.get('excess_total_return')}; oos_result={row.get('oos_result')}",
                        "rejection_type": "WEAK_RETURN",
                        "revisit_condition": "Revisit only if production scoring evidence materially improves in future validation.",
                    }
                )
            blocking = str(row.get("blocking_risks", ""))
            if "HIGH_DRAWDOWN" in blocking and str(row["risk_control_rule"]) == "no_filter":
                rows.append(
                    {
                        "generated_at": generated_at,
                        "configuration_name": str(row["candidate_name"]),
                        "reason": "Uncontrolled ranking path shows deep drawdown in portfolio simulation.",
                        "evidence": f"max_drawdown={row.get('max_drawdown')}; return_to_drawdown_ratio={row.get('return_to_drawdown_ratio')}",
                        "rejection_type": "HIGH_DRAWDOWN",
                        "revisit_condition": "Revisit with mandatory risk-control overlay and expanded OOS sample.",
                    }
                )
            oos = row.get("oos_result")
            if oos is not None and not pd.isna(oos) and float(oos) <= 0:
                rows.append(
                    {
                        "generated_at": generated_at,
                        "configuration_name": str(row["candidate_name"]),
                        "reason": "Out-of-sample excess after cost is not positive in robustness split.",
                        "evidence": f"oos_result={oos}",
                        "rejection_type": "WEAK_OOS",
                        "revisit_condition": "Revisit after additional 2025+ replay coverage.",
                    }
                )
    rows.extend(
        [
            {
                "generated_at": generated_at,
                "configuration_name": "paper_trading_launch",
                "reason": "Project stage remains validation/research; execution layer absent.",
                "evidence": "No broker, order, or paper pipeline integration in current scope.",
                "rejection_type": "PRODUCTION_NOT_READY",
                "revisit_condition": "Revisit after decision gate, execution simulation, and governance sign-off.",
            },
            {
                "generated_at": generated_at,
                "configuration_name": "production_final_score_immediate_change",
                "reason": "Insufficient combined OOS, drawdown, and governance evidence for production scoring change.",
                "evidence": "Decision gate blocked production score change despite stronger ranking-first alternatives.",
                "rejection_type": "PRODUCTION_NOT_READY",
                "revisit_condition": "Revisit after expanded OOS and formal scoring change review.",
            },
        ]
    )
    if not rows:
        return _empty_rejected_frame()
    return pd.DataFrame(rows, columns=REJECTED_COLUMNS)


def build_decision_gate_report(
    *,
    generated_at: str,
    summary_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    rejected_df: pd.DataFrame,
    inputs: dict[str, object],
) -> dict[str, object]:
    top_candidates = _top_candidate_configs(candidates_df, limit=3)
    return {
        "generated_at": generated_at,
        "status": "SUCCESS" if not summary_df.empty else "INSUFFICIENT_INPUT",
        "overall_verdict": "VALIDATION_COMPLETE_NOT_PRODUCTION_READY",
        "current_project_stage": "RANKING_VALIDATION_RESEARCH_COMPLETE",
        "production_readiness": {
            "ready_for_scoring_change": False,
            "ready_for_ranking_first_promotion": False,
            "note": "Ranking-first evidence is promising but blocked by OOS size, drawdown, and governance gaps.",
        },
        "paper_or_live_readiness": {
            "ready_for_paper": False,
            "ready_for_live": False,
            "decision": "BLOCKED_BY_INSUFFICIENT_EVIDENCE",
        },
        "strongest_evidence": _strongest_evidence(inputs, candidates_df),
        "weakest_evidence": _weakest_evidence(inputs),
        "approved_changes": [],
        "blocked_changes": [
            "production final_score formula change",
            "candidate label as investment selector",
            "paper trading launch",
            "live/broker execution integration",
        ],
        "candidate_configurations": top_candidates,
        "rejected_configurations": rejected_df.head(10).to_dict(orient="records") if not rejected_df.empty else [],
        "required_next_validation": [
            "Expand out-of-sample replay coverage beyond current 2025+ window.",
            "Run extended stress tests on top 2-3 risk-controlled candidate configurations.",
            "Improve sector mapping coverage before sector-concentration decisions.",
            "Define formal drawdown and exposure governance thresholds for any future promotion discussion.",
        ],
        "recommended_next_big_step": (
            "Candidate Portfolio Paper-Readiness Review: select 1-2 risk-controlled ranking configurations, "
            "expand OOS, and produce execution-friction-aware simulation before any scoring or live stage change."
        ),
        "do_not_do_next": list(DO_NOT_DO_NEXT),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "Decision gate output is governance synthesis, not a deployment approval.",
        ],
        "limitations": list(LIMITATIONS),
    }


def run_decision_gate_review(
    *,
    inputs: dict[str, object],
    generated_at: str | None,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    if _inputs_are_empty(inputs):
        report = build_decision_gate_report(
            generated_at=generated,
            summary_df=_empty_summary_frame(),
            candidates_df=_empty_candidate_frame(),
            rejected_df=_empty_rejected_frame(),
            inputs=inputs,
        )
        report["status"] = "INSUFFICIENT_INPUT"
        return {
            "decision_gate_summary": _empty_summary_frame(),
            "candidate_portfolio_configurations": _empty_candidate_frame(),
            "rejected_configurations": _empty_rejected_frame(),
            "decision_gate_report": report,
        }

    candidates = build_candidate_configurations(inputs, generated)
    summary = build_decision_summary(inputs, candidates, generated)
    rejected = build_rejected_configurations(candidates, inputs, generated)
    report = build_decision_gate_report(
        generated_at=generated,
        summary_df=summary,
        candidates_df=candidates,
        rejected_df=rejected,
        inputs=inputs,
    )
    return {
        "decision_gate_summary": summary,
        "candidate_portfolio_configurations": candidates,
        "rejected_configurations": rejected,
        "decision_gate_report": report,
    }


def update_decision_gate_review(config: ScoringConfig, generated_at: str) -> dict[str, Path]:
    review = config.decision_gate_review
    if not review.enabled:
        return {}

    output_dir = config.output_dir
    summary_path = output_dir / review.output_summary_file
    candidates_path = output_dir / review.output_candidate_configurations_file
    rejected_path = output_dir / review.output_rejected_configurations_file
    report_path = output_dir / review.output_report_file

    try:
        inputs = load_validation_inputs(output_dir)
        results = run_decision_gate_review(inputs=inputs, generated_at=generated_at)
        write_decision_summary(summary_path, results["decision_gate_summary"])
        write_candidate_configurations(candidates_path, results["candidate_portfolio_configurations"])
        write_rejected_configurations(rejected_path, results["rejected_configurations"])
        write_decision_gate_report(report_path, results["decision_gate_report"])
        return {
            "decision_gate_summary": summary_path,
            "candidate_portfolio_configurations": candidates_path,
            "rejected_configurations": rejected_path,
            "decision_gate_report": report_path,
        }
    except Exception as exc:
        error_report = build_decision_gate_report(
            generated_at=generated_at,
            summary_df=_empty_summary_frame(),
            candidates_df=_empty_candidate_frame(),
            rejected_df=_empty_rejected_frame(),
            inputs={},
        )
        error_report["status"] = "ERROR"
        error_report["error_type"] = type(exc).__name__
        error_report["error_message"] = str(exc)
        write_decision_summary(summary_path, _empty_summary_frame())
        write_candidate_configurations(candidates_path, _empty_candidate_frame())
        write_rejected_configurations(rejected_path, _empty_rejected_frame())
        write_decision_gate_report(report_path, error_report)
        return {
            "decision_gate_summary": summary_path,
            "candidate_portfolio_configurations": candidates_path,
            "rejected_configurations": rejected_path,
            "decision_gate_report": report_path,
        }


def write_decision_summary(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_summary_frame()).to_csv(path, index=False)
    return path


def write_candidate_configurations(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_candidate_frame()).to_csv(path, index=False)
    return path


def write_rejected_configurations(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_rejected_frame()).to_csv(path, index=False)
    return path


def write_decision_gate_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
    return path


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


def _decision_row(
    *,
    generated_at: str,
    decision_area: str,
    decision: str,
    confidence_level: str,
    evidence_summary: str,
    blocking_risks: str,
    required_next_validation: str,
) -> dict[str, object]:
    return {
        "generated_at": generated_at,
        "decision_area": decision_area,
        "decision": decision,
        "confidence_level": confidence_level,
        "evidence_summary": evidence_summary,
        "blocking_risks": blocking_risks,
        "required_next_validation": required_next_validation,
    }


def _metrics_from_row(row: pd.Series | None) -> dict[str, object]:
    if row is None:
        return {
            "total_return": pd.NA,
            "excess_total_return": pd.NA,
            "max_drawdown": pd.NA,
            "return_to_drawdown_ratio": pd.NA,
            "positive_period_rate": pd.NA,
            "average_turnover": pd.NA,
            "average_exposure": pd.NA,
        }
    return {
        "total_return": row.get("total_return", pd.NA),
        "excess_total_return": row.get("excess_total_return", pd.NA),
        "max_drawdown": row.get("max_drawdown", pd.NA),
        "return_to_drawdown_ratio": row.get("return_to_drawdown_ratio", pd.NA),
        "positive_period_rate": row.get("positive_period_rate", pd.NA),
        "average_turnover": row.get("average_turnover", pd.NA),
        "average_exposure": row.get("average_exposure", pd.NA),
    }


def _blocking_risks_for_config(
    *,
    ranking_model: str,
    risk_control_rule: str,
    max_drawdown: object,
    oos_result: float | None,
    robustness_report: dict[str, object],
) -> list[str]:
    risks: list[str] = []
    dd = pd.to_numeric(max_drawdown, errors="coerce")
    if pd.notna(dd) and float(dd) <= -0.35:
        risks.append("HIGH_DRAWDOWN")
    if risk_control_rule == "no_filter" and pd.notna(dd) and float(dd) <= -0.40:
        risks.append("RISK_NOT_ACCEPTABLE")
    if oos_result is not None and oos_result <= 0:
        risks.append("WEAK_OOS")
    sector_notes = _sector_note(ranking_model, robustness_report)
    if "concentration risk" in sector_notes.lower():
        risks.append("SECTOR_CONCENTRATION")
    if ranking_model == "production_final_score":
        risks.append("PRODUCTION_NOT_READY")
    return risks


def _regime_note(ranking_model: str, robustness_report: dict[str, object]) -> str:
    findings = robustness_report.get("regime_findings") or []
    matched = [str(item) for item in findings if ranking_model in str(item)]
    return matched[0] if matched else "No major regime-specific failure flagged."


def _sector_note(ranking_model: str, robustness_report: dict[str, object]) -> str:
    findings = robustness_report.get("sector_concentration_findings") or []
    matched = [str(item) for item in findings if ranking_model in str(item)]
    return matched[0] if matched else "Sector concentration appears broadly dispersed or mapping-limited."


def _production_score_evidence(
    score_diag: dict[str, object],
    robustness: dict[str, object],
    portfolio_report: dict[str, object],
) -> str:
    parts: list[str] = []
    if score_diag.get("key_findings"):
        parts.extend(str(item) for item in score_diag["key_findings"][:3])
    if robustness.get("out_of_sample_findings"):
        parts.append(str(robustness["out_of_sample_findings"][0]))
    if portfolio_report.get("benchmark_relative_findings"):
        parts.append(str(portfolio_report["benchmark_relative_findings"][0]))
    return " | ".join(parts) or "Production final_score evidence remains weaker than ranking-first alternatives."


def _label_selector_evidence(score_diag: dict[str, object]) -> str:
    findings = score_diag.get("key_findings") or []
    matched = [str(item) for item in findings if "Candidate" in str(item) or "Avoid" in str(item)]
    return " | ".join(matched[:2]) or "Label diagnostics indicate Candidate label is not a reliable selector."


def _ranking_first_evidence(robustness: dict[str, object], portfolio_report: dict[str, object]) -> str:
    parts = []
    if robustness.get("yearly_findings"):
        parts.append(str(robustness["yearly_findings"][0]))
    if portfolio_report.get("promising_findings"):
        parts.append(str(portfolio_report["promising_findings"][0]))
    return " | ".join(parts) or "Ranking-first alternatives show stronger validation evidence than production baseline."


def _model_candidate_evidence(candidates_df: pd.DataFrame, model: str) -> str:
    if candidates_df.empty:
        return f"No candidate configuration metrics loaded for {model}."
    subset = candidates_df[candidates_df["ranking_model"] == model].copy()
    if subset.empty:
        return f"No candidate configuration metrics loaded for {model}."
    subset["_rdd"] = pd.to_numeric(subset["return_to_drawdown_ratio"], errors="coerce")
    best = subset.sort_values("_rdd", ascending=False, kind="mergesort").iloc[0]
    return (
        f"Best reviewed path: {best['candidate_name']} with return_to_drawdown_ratio="
        f"{best.get('return_to_drawdown_ratio')} and max_drawdown={best.get('max_drawdown')}."
    )


def _risk_control_evidence(risk_report: dict[str, object]) -> str:
    parts = []
    if risk_report.get("promising_findings"):
        parts.append(str(risk_report["promising_findings"][0]))
    if risk_report.get("best_drawdown_reduction"):
        item = risk_report["best_drawdown_reduction"][0]
        if isinstance(item, dict):
            parts.append(
                f"{item.get('ranking_model')} {item.get('risk_control_rule')} drawdown improvement "
                f"{item.get('drawdown_improvement')}"
            )
    return " | ".join(parts) or "Risk controls can reduce drawdown but require return trade-off review."


def _top_candidate_configs(candidates_df: pd.DataFrame, *, limit: int) -> list[dict[str, object]]:
    if candidates_df.empty:
        return []
    frame = candidates_df.copy()
    frame = frame[frame["ranking_model"] != "production_final_score"]
    frame["_rdd"] = pd.to_numeric(frame["return_to_drawdown_ratio"], errors="coerce")
    frame = frame.dropna(subset=["_rdd"]).sort_values("_rdd", ascending=False, kind="mergesort")
    rows: list[dict[str, object]] = []
    for _, row in frame.head(limit).iterrows():
        rows.append(
            {
                "candidate_name": row["candidate_name"],
                "ranking_model": row["ranking_model"],
                "risk_control_rule": row["risk_control_rule"],
                "return_to_drawdown_ratio": row.get("return_to_drawdown_ratio"),
                "max_drawdown": row.get("max_drawdown"),
                "decision_status": row.get("decision_status"),
            }
        )
    return rows


def _strongest_evidence(inputs: dict[str, object], candidates_df: pd.DataFrame) -> list[str]:
    items: list[str] = []
    robustness = inputs.get("ranking_robustness_report") or {}
    if isinstance(robustness, dict) and robustness.get("yearly_findings"):
        items.append(str(robustness["yearly_findings"][0]))
    if not candidates_df.empty:
        top = _top_candidate_configs(candidates_df, limit=1)
        if top:
            items.append(
                f"Top candidate configuration: {top[0]['candidate_name']} "
                f"(return_to_drawdown_ratio={top[0].get('return_to_drawdown_ratio')})."
            )
    return items or ["Ranking-first alternatives outperform production baseline in multiple validation layers."]


def _weakest_evidence(inputs: dict[str, object]) -> list[str]:
    items: list[str] = []
    score_diag = inputs.get("score_diagnostics_report") or {}
    if isinstance(score_diag, dict):
        items.extend(str(item) for item in (score_diag.get("key_findings") or []) if "Candidate" in str(item))
    risk_report = inputs.get("risk_controlled_portfolio_report") or {}
    if isinstance(risk_report, dict):
        items.extend(str(item) for item in (risk_report.get("weak_findings") or [])[:2])
    return items or ["Drawdown and small OOS sample remain primary weaknesses."]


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


def _empty_candidate_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=CANDIDATE_COLUMNS)


def _empty_rejected_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=REJECTED_COLUMNS)
