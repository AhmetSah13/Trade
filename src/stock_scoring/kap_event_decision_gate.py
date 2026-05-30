from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import KapEventResearchConfig


def build_kap_event_decision_gate(
    events: pd.DataFrame,
    labels: pd.DataFrame,
    study: pd.DataFrame,
    summary: pd.DataFrame,
    config: KapEventResearchConfig,
    generated_at: str,
    readiness_report: dict[str, object] | None = None,
) -> dict[str, object]:
    valid_study = study[study["return_status"] == "OK"] if "return_status" in study.columns else pd.DataFrame()
    event_count = int(len(events))
    labeled_count = int(len(labels))
    valid_return_count = int(len(valid_study))
    blocking_reasons = list(readiness_report.get("blocking_reasons", [])) if readiness_report else []
    if blocking_reasons:
        evidence = "BLOCKED_BY_DATA_READINESS"
        decision = "BLOCKED_BY_INSUFFICIENT_EVIDENCE"
    else:
        evidence = _evidence_status(event_count, valid_return_count, summary, config)
        decision = _decision(evidence)
    milestone = (
        "BIST_KAP_REAL_DATA_INTAKE_BATCH_V1"
        if readiness_report is not None
        else "BIST_KAP_EVENT_RESEARCH_FEASIBILITY_V1"
    )
    return {
        "generated_at": generated_at,
        "milestone": milestone,
        "research_scope": "READ_ONLY_EVENT_RESEARCH",
        "benchmark": config.benchmark,
        "event_count": event_count,
        "labeled_event_count": labeled_count,
        "valid_event_return_count": valid_return_count,
        "event_type_count": int(events["event_type"].nunique()) if "event_type" in events.columns else 0,
        "blocking_reasons": blocking_reasons,
        "data_readiness_status": (
            readiness_report.get("data_readiness_status", "UNKNOWN") if readiness_report else "NOT_EVALUATED"
        ),
        "evidence_status": evidence,
        "decision": decision,
        "paper_live_usage": "BLOCKED",
        "production_scoring_change": "BLOCKED",
        "more_data_required": evidence != "PROMISING_RESEARCH_EVIDENCE",
        "minimum_next_data_need": (
            "Add verified KAP disclosures, cached source traces, and BIST price/benchmark data "
            "before interpreting event labels."
        ),
        "guardrails": [
            "Read-only research output only.",
            "No broker, order, paper, or live integration.",
            "KAP labels are non-decisive and require validation.",
            "Synthetic fixtures are tests only and do not support research conclusions.",
        ],
        "limitations": [
            "Manual CSV import is the initial safe fallback.",
            "Official KAP/MKK API integration is not implemented in this milestone.",
            "Offline label assist is cached and requires human review.",
        ],
    }


def write_kap_event_decision_gate(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _evidence_status(
    event_count: int,
    valid_return_count: int,
    summary: pd.DataFrame,
    config: KapEventResearchConfig,
) -> str:
    if event_count == 0:
        return "NO_EVENT_DATA"
    if valid_return_count == 0:
        return "NO_RETURN_VALIDATION_DATA"
    if event_count < config.min_events_for_watch or valid_return_count < config.min_events_for_watch:
        return "INSUFFICIENT_SAMPLE"
    if event_count < config.min_events_for_evidence or valid_return_count < config.min_events_for_evidence:
        return "PARTIAL_WATCH"
    if summary.empty:
        return "INSUFFICIENT_SAMPLE"
    strongest = pd.to_numeric(summary["average_excess_return"], errors="coerce").max()
    positive_rate = pd.to_numeric(summary["positive_rate"], errors="coerce").max()
    if strongest > 0 and positive_rate >= 0.55:
        return "PROMISING_RESEARCH_EVIDENCE"
    return "NO_CLEAR_SIGNAL_EVIDENCE"


def _decision(evidence: str) -> str:
    if evidence == "PROMISING_RESEARCH_EVIDENCE":
        return "CONTINUE_RESEARCH_VALIDATION"
    if evidence in {"PARTIAL_WATCH", "INSUFFICIENT_SAMPLE"}:
        return "COLLECT_MORE_DATA"
    return "BLOCKED_BY_INSUFFICIENT_EVIDENCE"
