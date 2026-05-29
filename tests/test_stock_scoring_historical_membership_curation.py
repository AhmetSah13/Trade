from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import HistoricalMembershipCurationConfig, ScoringConfig
from src.stock_scoring.data_expansion_review import contains_forbidden_action_language
from src.stock_scoring.historical_membership_curation import (
    MEMBERSHIP_TEMPLATE_COLUMNS,
    SOURCE_AUDIT_COLUMNS,
    SOURCE_REGISTRY_COLUMNS,
    STAGING_ISSUE_COLUMNS,
    VERIFICATION_LOG_COLUMNS,
    ensure_template_files,
    run_historical_membership_curation,
)

GENERATED_AT = "2026-01-01T00:00:00+00:00"

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]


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


def _config(tmp_path: Path, curation: HistoricalMembershipCurationConfig | None = None) -> ScoringConfig:
    universe = tmp_path / "universe.txt"
    universe.write_text("AAA\nBBB\n", encoding="utf-8")
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=universe,
        data_dir=tmp_path / "market",
        benchmark_dir=tmp_path / "market",
        output_dir=tmp_path / "outputs",
        historical_membership_curation=curation or _curation(tmp_path),
    )


def _write_staging(
    path: Path,
    rows: list[str],
    header: str = (
        "ticker,effective_from,effective_to,universe,source,source_as_of_date,notes\n"
    ),
) -> None:
    path.write_text(header + "".join(rows), encoding="utf-8")


def test_template_columns_correct(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    paths = ensure_template_files(curation)
    membership = pd.read_csv(paths["membership"])
    assert list(membership.columns) == MEMBERSHIP_TEMPLATE_COLUMNS
    registry = pd.read_csv(paths["source_registry"])
    assert list(registry.columns) == SOURCE_REGISTRY_COLUMNS
    verification = pd.read_csv(paths["verification_log"])
    assert list(verification.columns) == VERIFICATION_LOG_COLUMNS


def test_no_staging_data_blocked(tmp_path: Path) -> None:
    results = run_historical_membership_curation(
        config=_config(tmp_path),
        curation=_curation(tmp_path),
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_curation_report"]
    assert isinstance(report, dict)
    assert report["staging_status"] == "NO_STAGING_DATA"
    assert report["production_promotion_gate"] == "BLOCKED"
    assert report["production_file_should_be_created"] is False


def test_missing_required_fields_invalid_schema(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    bad = Path(curation.staging_file)
    bad.write_text("ticker,as_of_date\nAAA,2022-01-01\n", encoding="utf-8")
    results = run_historical_membership_curation(
        config=_config(tmp_path, curation),
        curation=curation,
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_curation_report"]
    assert isinstance(report, dict)
    assert report["staging_status"] == "INVALID_SCHEMA"
    assert report["schema_valid"] is False
    issues = results["historical_membership_staging_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert list(issues.columns) == STAGING_ISSUE_COLUMNS
    assert not issues[issues["issue_type"] == "MISSING_REQUIRED_FIELD"].empty


def test_missing_source_produces_blocked_issue(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    _write_staging(
        Path(curation.staging_file),
        ["AAA,2022-01-01,2026-12-31,fixture,,2026-01-01,missing source\n"],
    )
    results = run_historical_membership_curation(
        config=_config(tmp_path, curation),
        curation=curation,
        generated_at=GENERATED_AT,
    )
    issues = results["historical_membership_staging_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert not issues[issues["issue_type"] == "MISSING_SOURCE"].empty
    report = results["historical_membership_curation_report"]
    assert isinstance(report, dict)
    assert report["staging_status"] == "BLOCKED_BY_DATA_ISSUES"


def test_missing_source_registry_warning(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    _write_staging(
        Path(curation.staging_file),
        ["AAA,2022-01-01,2026-12-31,fixture,src_a,2026-01-01,row\n"],
    )
    results = run_historical_membership_curation(
        config=_config(tmp_path, curation),
        curation=curation,
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_curation_report"]
    assert isinstance(report, dict)
    assert report["source_registry_available"] is False
    assert report["staging_status"] == "NEEDS_SOURCE_VERIFICATION"
    issues = results["historical_membership_staging_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert not issues[
        issues["diagnostic_note"].astype(str).str.contains("Source registry file not present", na=False)
    ].empty


def test_source_registry_id_matching(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    _write_staging(
        Path(curation.staging_file),
        ["AAA,2022-01-01,2026-12-31,fixture,src_a,2026-01-01,row\n"],
    )
    Path(curation.source_registry_file).write_text(
        "source_id,source_name,source_type,coverage_start,coverage_end,universe,retrieval_method,license_or_usage_note,verification_status,notes\n"
        "src_a,Manual Source,manually_curated_public_record,2022-01-01,2026-12-31,fixture,manual,internal use,VERIFIED,ok\n",
        encoding="utf-8",
    )
    results = run_historical_membership_curation(
        config=_config(tmp_path, curation),
        curation=curation,
        generated_at=GENERATED_AT,
    )
    audit = results["historical_membership_source_audit"]
    assert isinstance(audit, pd.DataFrame)
    assert list(audit.columns) == SOURCE_AUDIT_COLUMNS
    src_a = audit[audit["source_id"] == "src_a"]
    assert not src_a.empty
    assert int(src_a.iloc[0]["referenced_row_count"]) == 1


def test_missing_verification_log_needs_source_verification(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    _write_staging(
        Path(curation.staging_file),
        ["AAA,2022-01-01,2026-12-31,fixture,src_a,2026-01-01,row\n"],
    )
    Path(curation.source_registry_file).write_text(
        "source_id,source_name,source_type,coverage_start,coverage_end,universe,retrieval_method,license_or_usage_note,verification_status,notes\n"
        "src_a,Manual Source,manually_curated_public_record,2022-01-01,2026-12-31,fixture,manual,internal use,VERIFIED,ok\n",
        encoding="utf-8",
    )
    results = run_historical_membership_curation(
        config=_config(tmp_path, curation),
        curation=curation,
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_curation_report"]
    assert isinstance(report, dict)
    assert report["verification_log_available"] is False
    assert report["staging_status"] == "NEEDS_SOURCE_VERIFICATION"


def test_duplicate_row_detected(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    row = "AAA,2022-01-01,2026-12-31,fixture,src_a,2026-01-01,dup\n"
    _write_staging(Path(curation.staging_file), [row, row])
    results = run_historical_membership_curation(
        config=_config(tmp_path, curation),
        curation=curation,
        generated_at=GENERATED_AT,
    )
    issues = results["historical_membership_staging_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert not issues[issues["issue_type"] == "DUPLICATE_ROW"].empty


def test_overlapping_effective_range_detected(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    _write_staging(
        Path(curation.staging_file),
        [
            "AAA,2022-01-01,2024-12-31,fixture,src_a,2026-01-01,a\n",
            "AAA,2024-06-01,2026-12-31,fixture,src_a,2026-01-01,b\n",
        ],
    )
    results = run_historical_membership_curation(
        config=_config(tmp_path, curation),
        curation=curation,
        generated_at=GENERATED_AT,
    )
    issues = results["historical_membership_staging_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert not issues[issues["issue_type"] == "OVERLAPPING_EFFECTIVE_RANGE"].empty


def test_production_file_should_be_created_never_true(tmp_path: Path) -> None:
    curation = _curation(tmp_path)
    _write_staging(
        Path(curation.staging_file),
        ["AAA,2022-01-01,2026-12-31,fixture,src_a,2026-01-01,row\n"],
    )
    Path(curation.source_registry_file).write_text(
        "source_id,source_name,source_type,coverage_start,coverage_end,universe,retrieval_method,license_or_usage_note,verification_status,notes\n"
        "src_a,Manual Source,manually_curated_public_record,2022-01-01,2026-12-31,fixture,manual,internal use,VERIFIED,ok\n",
        encoding="utf-8",
    )
    Path(curation.verification_log_file).write_text(
        "verification_id,ticker,universe,effective_from,effective_to,source_id,verified_by,verification_date,verification_method,verification_status,issue_notes\n"
        "v1,AAA,fixture,2022-01-01,2026-12-31,src_a,reviewer,2026-01-01,manual,VERIFIED,\n",
        encoding="utf-8",
    )
    results = run_historical_membership_curation(
        config=_config(tmp_path, curation),
        curation=curation,
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_curation_report"]
    assert isinstance(report, dict)
    assert report["production_file_should_be_created"] is False
    assert not Path(curation.production_file).exists()


def test_forbidden_language_absent(tmp_path: Path) -> None:
    results = run_historical_membership_curation(
        config=_config(tmp_path),
        curation=_curation(tmp_path),
        generated_at=GENERATED_AT,
    )
    report = results["historical_membership_curation_report"]
    assert isinstance(report, dict)
    assert not contains_forbidden_action_language(json.dumps(report))


def test_production_scoring_files_unchanged(tmp_path: Path) -> None:
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    run_historical_membership_curation(
        config=_config(tmp_path),
        curation=_curation(tmp_path),
        generated_at=GENERATED_AT,
    )
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    assert before == after
