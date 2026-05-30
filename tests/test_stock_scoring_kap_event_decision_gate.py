from __future__ import annotations

import pandas as pd

from src.stock_scoring.config import KapEventResearchConfig
from src.stock_scoring.kap_event_decision_gate import build_kap_event_decision_gate


def test_kap_event_decision_gate_blocks_when_no_events() -> None:
    report = build_kap_event_decision_gate(
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        KapEventResearchConfig(),
        "2026-01-01T00:00:00+00:00",
    )

    assert report["evidence_status"] == "NO_EVENT_DATA"
    assert report["decision"] == "BLOCKED_BY_INSUFFICIENT_EVIDENCE"
    assert report["paper_live_usage"] == "BLOCKED"
    assert report["production_scoring_change"] == "BLOCKED"


def test_kap_event_decision_gate_requires_more_data_for_small_sample() -> None:
    events = pd.DataFrame({"event_type": ["MATERIAL_DISCLOSURE"] * 2})
    labels = pd.DataFrame({"kap_label": ["NEEDS_REVIEW"] * 2})
    study = pd.DataFrame({"return_status": ["OK", "OK"]})
    summary = pd.DataFrame(
        {
            "average_excess_return": [0.02],
            "positive_rate": [1.0],
        }
    )

    report = build_kap_event_decision_gate(
        events,
        labels,
        study,
        summary,
        KapEventResearchConfig(min_events_for_watch=5, min_events_for_evidence=10),
        "2026-01-01T00:00:00+00:00",
    )

    assert report["evidence_status"] == "INSUFFICIENT_SAMPLE"
    assert report["decision"] == "COLLECT_MORE_DATA"


def test_kap_event_decision_gate_can_continue_research_without_unlocking_usage() -> None:
    events = pd.DataFrame({"event_type": ["MATERIAL_DISCLOSURE"] * 10})
    labels = pd.DataFrame({"kap_label": ["POTENTIALLY_POSITIVE"] * 10})
    study = pd.DataFrame({"return_status": ["OK"] * 10})
    summary = pd.DataFrame(
        {
            "average_excess_return": [0.02],
            "positive_rate": [0.6],
        }
    )

    report = build_kap_event_decision_gate(
        events,
        labels,
        study,
        summary,
        KapEventResearchConfig(min_events_for_watch=5, min_events_for_evidence=10),
        "2026-01-01T00:00:00+00:00",
    )

    assert report["evidence_status"] == "PROMISING_RESEARCH_EVIDENCE"
    assert report["decision"] == "CONTINUE_RESEARCH_VALIDATION"
    assert report["paper_live_usage"] == "BLOCKED"
