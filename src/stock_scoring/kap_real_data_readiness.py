from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import KapEventResearchConfig
from .kap_events import assess_kap_event_provenance


def build_kap_real_data_readiness_report(
    events: pd.DataFrame,
    study: pd.DataFrame,
    config: KapEventResearchConfig,
    generated_at: str,
) -> dict[str, object]:
    provenance = assess_kap_event_provenance(events)
    benchmark_path = Path(config.benchmark_file)
    benchmark_available = benchmark_path.exists() and _price_file_has_rows(benchmark_path)
    valid_study = study[study["return_status"] == "OK"] if "return_status" in study.columns else pd.DataFrame()
    valid_return_count = int(len(valid_study))
    event_count = int(provenance["event_count"])
    blocking_reasons = _blocking_reasons(
        provenance=provenance,
        event_count=event_count,
        valid_return_count=valid_return_count,
        benchmark_available=benchmark_available,
        config=config,
    )
    return {
        "generated_at": generated_at,
        "milestone": "BIST_KAP_REAL_DATA_INTAKE_BATCH_V1",
        "research_scope": "READ_ONLY_EVENT_RESEARCH",
        "manual_events_file": config.manual_events_file,
        "benchmark_file": config.benchmark_file,
        "market_data_dir": config.market_data_dir,
        "event_count": event_count,
        "valid_event_return_count": valid_return_count,
        "benchmark_available": benchmark_available,
        "provenance": provenance,
        "blocking_reasons": blocking_reasons,
        "data_readiness_status": "BLOCKED" if blocking_reasons else "READY_FOR_RESEARCH",
        "paper_live_usage": "BLOCKED",
        "production_scoring_change": "BLOCKED",
        "notes": [
            "Real evidence requires manually verified KAP rows with source_url and source_hash.",
            "Synthetic fixture rows are for tests only and block research conclusions.",
            "BIST ticker prices must exist under market_data_dir/{TICKER}.csv.",
            "XU100 benchmark prices must exist at benchmark_file.",
        ],
    }


def write_kap_real_data_readiness_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _blocking_reasons(
    provenance: dict[str, int],
    event_count: int,
    valid_return_count: int,
    benchmark_available: bool,
    config: KapEventResearchConfig,
) -> list[str]:
    reasons: list[str] = []
    if event_count == 0:
        reasons.append("NO_EVENT_DATA")
    if provenance["missing_source_url_count"] > 0:
        reasons.append("MISSING_SOURCE_URL")
    if provenance["missing_source_hash_count"] > 0:
        reasons.append("MISSING_SOURCE_HASH")
    if provenance["synthetic_event_count"] > 0:
        reasons.append("SYNTHETIC_EVENT_ROWS")
    if not benchmark_available:
        reasons.append("MISSING_BENCHMARK_DATA")
    if event_count > 0 and valid_return_count == 0:
        reasons.append("FORWARD_RETURNS_NOT_COMPUTABLE")
    if 0 < event_count < config.min_events_for_watch:
        reasons.append("INSUFFICIENT_EVENT_COUNT")
    return reasons


def _price_file_has_rows(path: Path) -> bool:
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    if "Date" not in frame.columns or "Close" not in frame.columns:
        return False
    frame = frame.dropna(subset=["Date", "Close"])
    return not frame.empty
