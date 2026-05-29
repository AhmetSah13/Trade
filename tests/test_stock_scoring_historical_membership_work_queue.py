from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import (
    DataExpansionReviewConfig,
    HistoricalMembershipCurationConfig,
    HistoricalMembershipWorkQueueConfig,
    ScoringConfig,
)
from src.stock_scoring.data_expansion_review import contains_forbidden_action_language
from src.stock_scoring.historical_membership_work_queue import (
    COLLECTION_QUEUE_COLUMNS,
    SOURCE_REVIEW_QUEUE_COLUMNS,
    STAGING_SUMMARY_COLUMNS,
    run_historical_membership_work_queue,
)

GENERATED_AT = "2026-01-01T00:00:00+00:00"
PRIMARY = ("MU", "AMD", "INTC", "QCOM", "CSCO")

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]


def _work_queue(tmp_path: Path) -> HistoricalMembershipWorkQueueConfig:
    return HistoricalMembershipWorkQueueConfig(
        enabled=True,
        universe_file=str(tmp_path / "universe.txt"),
        ticker_categories_file=str(tmp_path / "categories.csv"),
        staging_file=str(tmp_path / "historical_membership.staging.csv"),
        production_file=str(tmp_path / "historical_membership.csv"),
        source_registry_file=str(tmp_path / "historical_membership_sources.csv"),
        verification_log_file=str(tmp_path / "historical_membership_verification_log.csv"),
        replay_scores_file="historical_replay_scores.csv",
        manual_dry_run_snapshot_file="manual_dry_run_candidate_snapshot.csv",
    )


def _curation(tmp_path: Path) -> HistoricalMembershipCurationConfig:
    return HistoricalMembershipCurationConfig(
        enabled=True,
        template_file=str(tmp_path / "historical_membership.template.csv"),
        staging_file=str(tmp_path / "historical_membership.staging.csv"),
        production_file=str(tmp_path / "historical_membership.csv"),
        source_registry_template_file=str(tmp_path / "historical_membership_sources.template.csv"),
        verification_log_template_file=str(tmp_path / "historical_membership_verification_log.template.csv"),
        source_registry_file=str(tmp_path / "historical_membership_sources.csv"),
        verification_log_file=str(tmp_path / "historical_membership_verification_log.csv"),
    )


def _setup_base(tmp_path: Path) -> ScoringConfig:
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    (tmp_path / "universe.txt").write_text("AAA\nMU\nAMD\n", encoding="utf-8")
    (tmp_path / "categories.csv").write_text(
        "ticker,category\nAAA,tech\nMU,semis\nAMD,semis\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "run_date": ["2022-03-01", "2022-04-01", "2022-03-01"],
            "ticker": ["AAA", "AAA", "MU"],
        }
    ).to_csv(output_dir / "historical_replay_scores.csv", index=False)
    pd.DataFrame({"ticker": list(PRIMARY)}).to_csv(
        output_dir / "manual_dry_run_candidate_snapshot.csv",
        index=False,
    )
    (output_dir / "pit_readiness_report.json").write_text(
        json.dumps(
            {
                "pit_gate_status": "BLOCKED",
                "survivorship_risk_status": "NOT_CONTROLLED",
            }
        ),
        encoding="utf-8",
    )
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=tmp_path / "universe.txt",
        data_dir=tmp_path / "market",
        benchmark_dir=tmp_path / "market",
        output_dir=output_dir,
        ticker_categories_file=tmp_path / "categories.csv",
        data_expansion_review=DataExpansionReviewConfig(primary_observation_tickers=PRIMARY),
        historical_membership_curation=_curation(tmp_path),
        historical_membership_work_queue=_work_queue(tmp_path),
    )


def test_no_staging_collection_queue_ready_and_pit_blocked(tmp_path: Path) -> None:
    results = run_historical_membership_work_queue(
        config=_setup_base(tmp_path),
        work_queue=_work_queue(tmp_path),
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_work_queue_report"]
    assert isinstance(report, dict)
    assert report["overall_status"] == "COLLECTION_WORK_QUEUE_READY"
    assert report["pit_gate_status"] == "BLOCKED"
    assert report["survivorship_risk_status"] == "NOT_CONTROLLED"
    assert report["production_file_should_be_created"] is False


def test_collection_queue_has_required_columns(tmp_path: Path) -> None:
    results = run_historical_membership_work_queue(
        config=_setup_base(tmp_path),
        work_queue=_work_queue(tmp_path),
        generated_at=GENERATED_AT,
    )
    queue = results["historical_membership_collection_queue"]
    assert isinstance(queue, pd.DataFrame)
    assert list(queue.columns) == COLLECTION_QUEUE_COLUMNS
    assert not queue.empty


def test_primary_observation_tickers_high_priority(tmp_path: Path) -> None:
    results = run_historical_membership_work_queue(
        config=_setup_base(tmp_path),
        work_queue=_work_queue(tmp_path),
        generated_at=GENERATED_AT,
    )
    queue = results["historical_membership_collection_queue"]
    assert isinstance(queue, pd.DataFrame)
    mu = queue[queue["ticker"] == "MU"].iloc[0]
    assert mu["priority"] == "HIGH"


def test_coverage_window_from_replay_dates(tmp_path: Path) -> None:
    results = run_historical_membership_work_queue(
        config=_setup_base(tmp_path),
        work_queue=_work_queue(tmp_path),
        generated_at=GENERATED_AT,
    )
    queue = results["historical_membership_collection_queue"]
    assert isinstance(queue, pd.DataFrame)
    row = queue.iloc[0]
    assert row["required_coverage_start"] == "2022-03-01"
    assert row["required_coverage_end"] == "2022-04-01"
    assert int(row["replay_date_count"]) == 2


def test_missing_source_registry_not_available_review(tmp_path: Path) -> None:
    results = run_historical_membership_work_queue(
        config=_setup_base(tmp_path),
        work_queue=_work_queue(tmp_path),
        generated_at=GENERATED_AT,
    )
    review = results["historical_membership_source_review_queue"]
    assert isinstance(review, pd.DataFrame)
    assert list(review.columns) == SOURCE_REVIEW_QUEUE_COLUMNS
    assert review.iloc[0]["diagnostic_note"] == "EMPTY_SOURCE_REGISTRY"


def test_staging_schema_validation(tmp_path: Path) -> None:
    config = _setup_base(tmp_path)
    wq = _work_queue(tmp_path)
    Path(wq.staging_file).write_text(
        "ticker,effective_from,effective_to,universe,source,source_as_of_date,notes\n"
        "AAA,2022-01-01,2026-12-31,fixture,src_a,2026-01-01,row\n",
        encoding="utf-8",
    )
    results = run_historical_membership_work_queue(
        config=config,
        work_queue=wq,
        generated_at=GENERATED_AT,
    )
    summary = results["historical_membership_staging_validation_summary"]
    assert isinstance(summary, pd.DataFrame)
    assert list(summary.columns) == STAGING_SUMMARY_COLUMNS
    assert int(summary.iloc[0]["row_count"]) == 1


def test_invalid_staging_schema_blocked(tmp_path: Path) -> None:
    config = _setup_base(tmp_path)
    wq = _work_queue(tmp_path)
    Path(wq.staging_file).write_text("ticker,as_of\nAAA,2022-01-01\n", encoding="utf-8")
    results = run_historical_membership_work_queue(
        config=config,
        work_queue=wq,
        generated_at=GENERATED_AT,
    )
    summary = results["historical_membership_staging_validation_summary"]
    report = results["historical_membership_work_queue_report"]
    assert isinstance(summary, pd.DataFrame)
    assert summary.iloc[0]["staging_status"] == "INVALID_SCHEMA"
    assert isinstance(report, dict)
    assert report["overall_status"] == "STAGING_BLOCKED_BY_ISSUES"


def test_verified_staging_does_not_auto_create_production(tmp_path: Path) -> None:
    config = _setup_base(tmp_path)
    wq = _work_queue(tmp_path)
    Path(wq.staging_file).write_text(
        "ticker,effective_from,effective_to,universe,source,source_as_of_date,notes\n"
        "AAA,2022-01-01,2026-12-31,fixture,src_a,2026-01-01,row\n",
        encoding="utf-8",
    )
    Path(wq.source_registry_file).write_text(
        "source_id,source_name,source_type,coverage_start,coverage_end,universe,retrieval_method,license_or_usage_note,verification_status,notes\n"
        "src_a,Manual Source,manually_curated_public_record,2022-01-01,2026-12-31,fixture,manual,internal use,VERIFIED,ok\n",
        encoding="utf-8",
    )
    Path(wq.verification_log_file).write_text(
        "verification_id,ticker,universe,effective_from,effective_to,source_id,verified_by,verification_date,verification_method,verification_status,issue_notes\n"
        "v1,AAA,fixture,2022-01-01,2026-12-31,src_a,reviewer,2026-01-01,manual,VERIFIED,\n",
        encoding="utf-8",
    )
    results = run_historical_membership_work_queue(
        config=config,
        work_queue=wq,
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_work_queue_report"]
    assert isinstance(report, dict)
    assert report["production_file_should_be_created"] is False
    assert not Path(wq.production_file).exists()


def test_forbidden_language_absent(tmp_path: Path) -> None:
    results = run_historical_membership_work_queue(
        config=_setup_base(tmp_path),
        work_queue=_work_queue(tmp_path),
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_work_queue_report"]
    assert isinstance(report, dict)
    assert not contains_forbidden_action_language(json.dumps(report))


def test_production_scoring_files_unchanged(tmp_path: Path) -> None:
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    run_historical_membership_work_queue(
        config=_setup_base(tmp_path),
        work_queue=_work_queue(tmp_path),
        generated_at=GENERATED_AT,
    )
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    assert before == after
