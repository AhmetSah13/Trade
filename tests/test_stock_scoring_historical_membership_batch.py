from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import HistoricalMembershipBatchConfig, ScoringConfig
from src.stock_scoring.data_expansion_review import contains_forbidden_action_language
from src.stock_scoring.historical_membership_batch import (
    CHECKLIST_COLUMNS,
    REQUIRED_RECORDS_COLUMNS,
    SOURCE_REGISTRY_COLUMNS,
    STAGING_COLUMNS,
    VERIFICATION_LOG_COLUMNS,
    run_historical_membership_batch,
    template_has_fabricated_dates,
)

GENERATED_AT = "2026-01-01T00:00:00+00:00"
TARGET = ("MU", "AMD", "INTC", "QCOM", "CSCO")

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]


def _batch(tmp_path: Path) -> HistoricalMembershipBatchConfig:
    return HistoricalMembershipBatchConfig(
        enabled=True,
        batch_id="batch1_primary_observation",
        target_tickers=TARGET,
        collection_queue_file="historical_membership_collection_queue.csv",
        output_required_records_file="historical_membership_batch1_required_records.csv",
        output_verification_checklist_file="historical_membership_batch1_verification_checklist.csv",
        output_plan_file="historical_membership_batch1_plan.json",
        staging_template_file=str(tmp_path / "data" / "historical_membership.staging.batch1.template.csv"),
        source_registry_template_file=str(
            tmp_path / "data" / "historical_membership_sources.batch1.template.csv"
        ),
        verification_log_template_file=str(
            tmp_path / "data" / "historical_membership_verification_log.batch1.template.csv"
        ),
        collection_doc_file=str(tmp_path / "docs" / "HISTORICAL_MEMBERSHIP_BATCH1_COLLECTION.md"),
    )


def _config(tmp_path: Path, batch: HistoricalMembershipBatchConfig | None = None) -> ScoringConfig:
    output_dir = tmp_path / "outputs"
    output_dir.mkdir(parents=True)
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "docs").mkdir(exist_ok=True)
    pd.DataFrame(
        {
            "generated_at": [GENERATED_AT] * 5,
            "ticker": list(TARGET),
            "universe": ["fixture"] * 5,
            "required_coverage_start": ["2022-03-01"] * 5,
            "required_coverage_end": ["2022-04-01"] * 5,
            "replay_date_count": [2] * 5,
            "missing_replay_date_count": [2] * 5,
            "priority": ["HIGH"] * 5,
            "sector": ["semis"] * 5,
            "current_membership_status": ["MISSING"] * 5,
            "required_action": ["COLLECT_MEMBERSHIP_INTERVAL"] * 5,
            "suggested_record_shape": ["ticker,effective_from,effective_to,universe,source,source_as_of_date,notes"] * 5,
            "diagnostic_note": ["collect"] * 5,
        }
    ).to_csv(output_dir / "historical_membership_collection_queue.csv", index=False)
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=tmp_path / "universe.txt",
        data_dir=tmp_path / "market",
        benchmark_dir=tmp_path / "market",
        output_dir=output_dir,
        historical_membership_batch=batch or _batch(tmp_path),
    )


def test_batch_target_tickers_selected(tmp_path: Path) -> None:
    results = run_historical_membership_batch(
        config=_config(tmp_path),
        batch=_batch(tmp_path),
        generated_at=GENERATED_AT,
    )
    plan = results["historical_membership_batch1_plan"]
    assert isinstance(plan, dict)
    assert list(plan["target_tickers"]) == list(TARGET)


def test_required_records_columns(tmp_path: Path) -> None:
    results = run_historical_membership_batch(
        config=_config(tmp_path),
        batch=_batch(tmp_path),
        generated_at=GENERATED_AT,
    )
    records = results["historical_membership_batch1_required_records"]
    assert isinstance(records, pd.DataFrame)
    assert list(records.columns) == REQUIRED_RECORDS_COLUMNS
    assert set(records["ticker"]) == set(TARGET)


def test_template_schemas(tmp_path: Path) -> None:
    batch = _batch(tmp_path)
    run_historical_membership_batch(
        config=_config(tmp_path, batch),
        batch=batch,
        generated_at=GENERATED_AT,
    )
    staging = pd.read_csv(batch.staging_template_file)
    sources = pd.read_csv(batch.source_registry_template_file)
    verification = pd.read_csv(batch.verification_log_template_file)
    assert list(staging.columns) == STAGING_COLUMNS
    assert list(sources.columns) == SOURCE_REGISTRY_COLUMNS
    assert list(verification.columns) == VERIFICATION_LOG_COLUMNS


def test_templates_no_fabricated_dates(tmp_path: Path) -> None:
    batch = _batch(tmp_path)
    run_historical_membership_batch(
        config=_config(tmp_path, batch),
        batch=batch,
        generated_at=GENERATED_AT,
    )
    assert not template_has_fabricated_dates(Path(batch.staging_template_file))
    assert not template_has_fabricated_dates(Path(batch.verification_log_template_file))


def test_verification_checklist_per_ticker(tmp_path: Path) -> None:
    results = run_historical_membership_batch(
        config=_config(tmp_path),
        batch=_batch(tmp_path),
        generated_at=GENERATED_AT,
    )
    checklist = results["historical_membership_batch1_verification_checklist"]
    assert isinstance(checklist, pd.DataFrame)
    assert list(checklist.columns) == CHECKLIST_COLUMNS
    for ticker in TARGET:
        rows = checklist[checklist["ticker"] == ticker]
        assert len(rows) >= 10
        assert "Confirm effective_from date" in set(rows["checklist_item"])


def test_plan_ready_for_manual_collection(tmp_path: Path) -> None:
    results = run_historical_membership_batch(
        config=_config(tmp_path),
        batch=_batch(tmp_path),
        generated_at=GENERATED_AT,
    )
    plan = results["historical_membership_batch1_plan"]
    assert isinstance(plan, dict)
    assert plan["batch_status"] == "READY_FOR_MANUAL_COLLECTION"
    assert plan["promotion_policy"]["batch_template_creates_production_dataset"] is False


def test_production_file_not_created(tmp_path: Path) -> None:
    batch = _batch(tmp_path)
    production = tmp_path / "data" / "historical_membership.csv"
    run_historical_membership_batch(
        config=_config(tmp_path, batch),
        batch=batch,
        generated_at=GENERATED_AT,
    )
    assert not production.exists()


def test_missing_collection_queue_skip(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config = ScoringConfig(
        universe=config.universe,
        benchmark=config.benchmark,
        ticker_file=config.ticker_file,
        data_dir=config.data_dir,
        benchmark_dir=config.benchmark_dir,
        output_dir=tmp_path / "empty_outputs",
        historical_membership_batch=_batch(tmp_path),
    )
    (tmp_path / "empty_outputs").mkdir()
    results = run_historical_membership_batch(
        config=config,
        batch=_batch(tmp_path),
        generated_at=GENERATED_AT,
    )
    plan = results["historical_membership_batch1_plan"]
    assert isinstance(plan, dict)
    assert plan["batch_status"] == "COLLECTION_QUEUE_MISSING"


def test_coverage_window_from_queue(tmp_path: Path) -> None:
    results = run_historical_membership_batch(
        config=_config(tmp_path),
        batch=_batch(tmp_path),
        generated_at=GENERATED_AT,
    )
    plan = results["historical_membership_batch1_plan"]
    assert isinstance(plan, dict)
    assert plan["required_coverage_window"]["start"] == "2022-03-01"
    assert plan["required_coverage_window"]["end"] == "2022-04-01"


def test_forbidden_language_absent(tmp_path: Path) -> None:
    results = run_historical_membership_batch(
        config=_config(tmp_path),
        batch=_batch(tmp_path),
        generated_at=GENERATED_AT,
    )
    plan = results["historical_membership_batch1_plan"]
    assert isinstance(plan, dict)
    assert not contains_forbidden_action_language(json.dumps(plan))


def test_production_scoring_files_unchanged(tmp_path: Path) -> None:
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    run_historical_membership_batch(
        config=_config(tmp_path),
        batch=_batch(tmp_path),
        generated_at=GENERATED_AT,
    )
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    assert before == after
