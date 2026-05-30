from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import KapEventResearchConfig, load_kap_event_research_config
from src.stock_scoring.kap_event_decision_gate import build_kap_event_decision_gate
from src.stock_scoring.kap_event_ingestion import run_kap_event_research_only, update_kap_event_research
from src.stock_scoring.kap_events import (
    MANUAL_REAL_DATA_COLUMNS,
    normalize_kap_events,
    validate_manual_real_data_schema,
)
from src.stock_scoring.kap_real_data_readiness import build_kap_real_data_readiness_report


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "kap"


def _write_bist_prices(market_dir: Path) -> None:
    market_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2026-01-01", periods=30)
    pd.DataFrame(
        {
            "Date": [date.date().isoformat() for date in dates],
            "Close": [100 + index for index in range(len(dates))],
        }
    ).to_csv(market_dir / "THYAO.csv", index=False)
    pd.DataFrame(
        {
            "Date": [date.date().isoformat() for date in dates],
            "Close": [200 + index for index in range(len(dates))],
        }
    ).to_csv(market_dir / "XU100.csv", index=False)


def _verified_event_row(
    notification_id: str = "KAP-REAL-001",
    source_url: str = "https://kap.org.tr/example/001",
    source_hash: str = "c" * 64,
    ingestion_method: str = "manual_verified",
) -> dict[str, str]:
    return {
        "notification_id": notification_id,
        "ticker": "THYAO",
        "company_name": "Turk Hava Yollari",
        "published_at": "2026-01-02",
        "disclosure_type": "MATERIAL_DISCLOSURE",
        "subject": "Yeni is iliskisi",
        "summary_text": "Sirket yeni sozlesme acikladi.",
        "raw_text": "Ham bildirim metni.",
        "source_url": source_url,
        "source_hash": source_hash,
        "collected_at": "2026-01-02T10:00:00+00:00",
        "ingestion_method": ingestion_method,
    }


def test_load_kap_event_research_config_from_standalone_yaml() -> None:
    config = load_kap_event_research_config("configs/kap_event_research.yaml")

    assert config.enabled is True
    assert config.manual_events_file == "data/kap_events_manual_sample.csv"
    assert config.require_explicit_provenance is True
    assert config.output_readiness_report_file == "kap_real_data_readiness_report.json"


def test_validate_manual_real_data_schema_requires_all_columns() -> None:
    raw = pd.DataFrame({"ticker": ["THYAO"], "published_at": ["2026-01-02"]})

    with pytest.raises(ValueError, match="missing required columns"):
        validate_manual_real_data_schema(raw)


def test_validate_manual_real_data_schema_accepts_full_manual_row() -> None:
    raw = pd.DataFrame([_verified_event_row()])
    validate_manual_real_data_schema(raw)
    assert set(MANUAL_REAL_DATA_COLUMNS).issubset(set(raw.columns))


def test_normalize_kap_events_blocks_missing_source_url_in_provenance_flags() -> None:
    row = _verified_event_row(source_url="")
    events = normalize_kap_events(pd.DataFrame([row]), require_explicit_provenance=True)

    assert bool(events.loc[0, "needs_human_review"]) is True
    assert events.loc[0, "data_quality_status"] == "WARNING"


def test_normalize_kap_events_flags_synthetic_ingestion_method() -> None:
    row = _verified_event_row(ingestion_method="synthetic_fixture")
    events = normalize_kap_events(pd.DataFrame([row]), require_explicit_provenance=True)

    assert events.loc[0, "ingestion_method"] == "synthetic_fixture"
    assert bool(events.loc[0, "needs_human_review"]) is True


def test_kap_real_data_readiness_blocks_missing_source_url_and_hash() -> None:
    events = pd.DataFrame(
        [
            {
                "source_url": "",
                "source_hash": "",
                "ingestion_method": "manual_verified",
                "needs_human_review": True,
            }
        ]
    )
    report = build_kap_real_data_readiness_report(
        events,
        pd.DataFrame(),
        KapEventResearchConfig(),
        "2026-01-01T00:00:00+00:00",
    )

    assert "MISSING_SOURCE_URL" in report["blocking_reasons"]
    assert "MISSING_SOURCE_HASH" in report["blocking_reasons"]
    assert report["data_readiness_status"] == "BLOCKED"


def test_kap_real_data_readiness_blocks_missing_benchmark() -> None:
    events = pd.DataFrame(
        [
            {
                "source_url": "https://kap.org.tr/example",
                "source_hash": "d" * 64,
                "ingestion_method": "manual_verified",
                "needs_human_review": False,
            }
        ]
    )
    report = build_kap_real_data_readiness_report(
        events,
        pd.DataFrame({"return_status": ["MISSING_PRICE_DATA"]}),
        KapEventResearchConfig(benchmark_file="data/does_not_exist/XU100.csv"),
        "2026-01-01T00:00:00+00:00",
    )

    assert "MISSING_BENCHMARK_DATA" in report["blocking_reasons"]
    assert "FORWARD_RETURNS_NOT_COMPUTABLE" in report["blocking_reasons"]
    assert "INSUFFICIENT_EVENT_COUNT" in report["blocking_reasons"]


def test_kap_event_decision_gate_blocks_when_readiness_has_blocking_reasons() -> None:
    readiness = {
        "blocking_reasons": ["MISSING_SOURCE_URL"],
        "data_readiness_status": "BLOCKED",
    }
    report = build_kap_event_decision_gate(
        pd.DataFrame({"event_type": ["MATERIAL_DISCLOSURE"]}),
        pd.DataFrame(),
        pd.DataFrame({"return_status": ["OK"]}),
        pd.DataFrame({"average_excess_return": [0.05], "positive_rate": [0.8]}),
        KapEventResearchConfig(),
        "2026-01-01T00:00:00+00:00",
        readiness_report=readiness,
    )

    assert report["evidence_status"] == "BLOCKED_BY_DATA_READINESS"
    assert report["decision"] == "BLOCKED_BY_INSUFFICIENT_EVIDENCE"
    assert report["paper_live_usage"] == "BLOCKED"


def test_kap_only_runner_writes_outputs_in_temp_directory(tmp_path: Path) -> None:
    market_dir = tmp_path / "bist"
    _write_bist_prices(market_dir)
    events_path = tmp_path / "kap_events.csv"
    pd.DataFrame([_verified_event_row()]).to_csv(events_path, index=False)

    config = KapEventResearchConfig(
        enabled=True,
        output_dir=tmp_path / "outputs",
        manual_events_file=str(events_path),
        market_data_dir=str(market_dir),
        benchmark_file=str(market_dir / "XU100.csv"),
        horizons=(1, 5),
        min_events_for_watch=20,
        require_explicit_provenance=True,
    )
    result = run_kap_event_research_only(config, "2026-01-01T00:00:00+00:00")

    output_dir = tmp_path / "outputs"
    assert result["mode"] == "KAP_EVENT_RESEARCH_ONLY"
    assert (output_dir / "kap_events_normalized.csv").exists()
    assert (output_dir / "kap_event_labels.csv").exists()
    assert (output_dir / "kap_event_study.csv").exists()
    assert (output_dir / "kap_event_type_summary.csv").exists()
    assert (output_dir / "kap_event_decision_gate.json").exists()
    assert (output_dir / "kap_real_data_readiness_report.json").exists()
    gate = json.loads((output_dir / "kap_event_decision_gate.json").read_text(encoding="utf-8"))
    assert gate["decision"] == "BLOCKED_BY_INSUFFICIENT_EVIDENCE"
    assert "INSUFFICIENT_EVENT_COUNT" in gate["blocking_reasons"]


def test_kap_only_export_mode_with_fixture_dataset_blocks_synthetic_rows(tmp_path: Path) -> None:
    market_dir = tmp_path / "bist"
    _write_bist_prices(market_dir)
    fixture_events = FIXTURES_DIR / "kap_events_fixture.csv"
    config = KapEventResearchConfig(
        enabled=True,
        output_dir=tmp_path / "outputs",
        manual_events_file=str(fixture_events),
        market_data_dir=str(market_dir),
        benchmark_file=str(market_dir / "XU100.csv"),
        horizons=(1,),
        require_explicit_provenance=True,
    )

    paths = update_kap_event_research(config, config.output_dir, "2026-01-01T00:00:00+00:00")
    readiness = json.loads(
        paths["kap_real_data_readiness_report"].read_text(encoding="utf-8")
    )

    assert "SYNTHETIC_EVENT_ROWS" in readiness["blocking_reasons"]
    assert readiness["data_readiness_status"] == "BLOCKED"
