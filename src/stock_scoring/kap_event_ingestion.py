from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import KapEventResearchConfig
from .kap_event_decision_gate import build_kap_event_decision_gate, write_kap_event_decision_gate
from .kap_event_study import build_kap_event_study, write_kap_event_study
from .kap_events import (
    KAP_EVENT_COLUMNS,
    normalize_kap_events,
    validate_manual_real_data_schema,
    write_normalized_events,
)
from .kap_label_engine import LABEL_COLUMNS, label_kap_events
from .kap_real_data_readiness import build_kap_real_data_readiness_report, write_kap_real_data_readiness_report


def ingest_kap_events(config: KapEventResearchConfig, output_dir: Path) -> tuple[pd.DataFrame, Path]:
    output_path = output_dir / config.output_events_file
    manual_path = Path(config.manual_events_file)
    if not manual_path.exists():
        events = pd.DataFrame(columns=KAP_EVENT_COLUMNS)
        write_normalized_events(output_path, events)
        return events, output_path

    raw = pd.read_csv(manual_path)
    if config.require_explicit_provenance:
        validate_manual_real_data_schema(raw)
    events = normalize_kap_events(
        raw,
        ingestion_method="manual_verified",
        require_explicit_provenance=config.require_explicit_provenance,
    )
    write_normalized_events(output_path, events)
    return events, output_path


def update_kap_event_research(
    config: KapEventResearchConfig,
    output_dir: Path,
    generated_at: str,
    *,
    include_readiness_report: bool = True,
) -> dict[str, Path]:
    if not config.enabled:
        return {}

    events, events_path = ingest_kap_events(config, output_dir)
    labels_path = output_dir / config.output_labels_file
    cache_path = output_dir / config.label_cache_file
    labels = label_kap_events(events, cache_path) if not events.empty else pd.DataFrame(columns=LABEL_COLUMNS)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(labels_path, index=False)

    study, summary = build_kap_event_study(events, labels, config)
    study_path = output_dir / config.output_study_file
    summary_path = output_dir / config.output_type_summary_file
    write_kap_event_study(study_path, summary_path, study, summary)

    readiness_report = None
    readiness_path = output_dir / config.output_readiness_report_file
    if include_readiness_report:
        readiness_report = build_kap_real_data_readiness_report(events, study, config, generated_at)
        write_kap_real_data_readiness_report(readiness_path, readiness_report)

    gate = build_kap_event_decision_gate(
        events, labels, study, summary, config, generated_at, readiness_report=readiness_report
    )
    gate_path = output_dir / config.output_decision_gate_file
    write_kap_event_decision_gate(gate_path, gate)

    paths = {
        "kap_events_normalized": events_path,
        "kap_event_labels": labels_path,
        "kap_event_study": study_path,
        "kap_event_type_summary": summary_path,
        "kap_event_decision_gate": gate_path,
    }
    if include_readiness_report:
        paths["kap_real_data_readiness_report"] = readiness_path
    return paths


def run_kap_event_research_only(config: KapEventResearchConfig, generated_at: str) -> dict[str, object]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = update_kap_event_research(config, output_dir, generated_at, include_readiness_report=True)
    gate_path = paths.get("kap_event_decision_gate")
    gate_report: dict[str, object] = {}
    if gate_path and gate_path.exists():
        import json

        gate_report = json.loads(gate_path.read_text(encoding="utf-8"))
    return {
        "status": "SUCCESS",
        "read_only_scope": "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE",
        "mode": "KAP_EVENT_RESEARCH_ONLY",
        "output_dir": str(output_dir),
        "output_files": {name: str(path) for name, path in paths.items()},
        "decision_gate_status": gate_report.get("decision"),
        "evidence_status": gate_report.get("evidence_status"),
        "blocking_reasons": gate_report.get("blocking_reasons", []),
    }
