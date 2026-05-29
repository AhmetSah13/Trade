from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import HistoricalMembershipCurationConfig, ScoringConfig
from .pit_membership import (
    MEMBERSHIP_STATUS_INVALID_SCHEMA,
    MEMBERSHIP_STATUS_MISSING,
    MEMBERSHIP_STATUS_VALID,
    PIT_REQUIRED_FIELDS,
    SYNTHETIC_SOURCE_MARKERS,
    count_overlapping_membership_rows,
    load_historical_membership_file,
)
from .score_return_validation import INTERPRETATION_GUARDRAILS
from .sector_mapping import load_universe_tickers

MEMBERSHIP_TEMPLATE_COLUMNS = list(PIT_REQUIRED_FIELDS)

SOURCE_REGISTRY_COLUMNS = [
    "source_id",
    "source_name",
    "source_type",
    "coverage_start",
    "coverage_end",
    "universe",
    "retrieval_method",
    "license_or_usage_note",
    "verification_status",
    "notes",
]

VERIFICATION_LOG_COLUMNS = [
    "verification_id",
    "ticker",
    "universe",
    "effective_from",
    "effective_to",
    "source_id",
    "verified_by",
    "verification_date",
    "verification_method",
    "verification_status",
    "issue_notes",
]

STAGING_ISSUE_COLUMNS = [
    "generated_at",
    "row_number",
    "ticker",
    "universe",
    "issue_type",
    "severity",
    "diagnostic_note",
]

SOURCE_AUDIT_COLUMNS = [
    "generated_at",
    "source_id",
    "source_name",
    "source_type",
    "verification_status",
    "referenced_row_count",
    "coverage_start",
    "coverage_end",
    "audit_status",
    "diagnostic_note",
]

SOURCE_REGISTRY_REQUIRED = (
    "source_id",
    "source_name",
    "source_type",
    "verification_status",
)

VERIFIED_REGISTRY_STATUSES = frozenset({"VERIFIED", "PARTIALLY_VERIFIED"})
VERIFIED_LOG_STATUSES = frozenset({"VERIFIED"})


def ensure_template_files(curation: HistoricalMembershipCurationConfig) -> dict[str, Path]:
    paths = {
        "membership": Path(curation.template_file),
        "source_registry": Path(curation.source_registry_template_file),
        "verification_log": Path(curation.verification_log_template_file),
    }
    if not paths["membership"].exists():
        _write_template_csv(paths["membership"], MEMBERSHIP_TEMPLATE_COLUMNS)
    if not paths["source_registry"].exists():
        _write_template_csv(
            paths["source_registry"],
            SOURCE_REGISTRY_COLUMNS,
            example_row={
                "source_id": "example_source_id",
                "source_name": "Replace with verified source name",
                "source_type": "unknown",
                "coverage_start": "",
                "coverage_end": "",
                "universe": "sp500",
                "retrieval_method": "manual",
                "license_or_usage_note": "Document license or usage constraints",
                "verification_status": "UNVERIFIED",
                "notes": "Template example only; remove before production use.",
            },
        )
    if not paths["verification_log"].exists():
        _write_template_csv(paths["verification_log"], VERIFICATION_LOG_COLUMNS)
    return paths


def run_historical_membership_curation(
    *,
    config: ScoringConfig,
    curation: HistoricalMembershipCurationConfig,
    generated_at: str,
) -> dict[str, object]:
    ensure_template_files(curation)
    staging_path = Path(curation.staging_file)
    production_path = Path(curation.production_file)
    registry_path = Path(curation.source_registry_file)
    verification_path = Path(curation.verification_log_file)

    if not staging_path.exists():
        return _no_staging_result(
            generated_at=generated_at,
            staging_path=staging_path,
            production_path=production_path,
            registry_path=registry_path,
            verification_path=verification_path,
        )

    frame, status, messages = load_historical_membership_file(staging_path)
    issues = build_staging_issues(
        frame=frame,
        status=status,
        config=config,
        generated_at=generated_at,
        registry_path=registry_path,
        verification_path=verification_path,
    )
    source_audit = build_source_audit(
        frame=frame if status == MEMBERSHIP_STATUS_VALID else pd.DataFrame(),
        registry_path=registry_path,
        generated_at=generated_at,
    )
    report = build_curation_report(
        generated_at=generated_at,
        staging_path=staging_path,
        production_path=production_path,
        registry_path=registry_path,
        verification_path=verification_path,
        frame=frame,
        status=status,
        messages=messages,
        issues=issues,
        source_audit=source_audit,
    )
    return {
        "historical_membership_curation_report": report,
        "historical_membership_staging_issues": issues,
        "historical_membership_source_audit": source_audit,
    }


def build_staging_issues(
    *,
    frame: pd.DataFrame,
    status: str,
    config: ScoringConfig,
    generated_at: str,
    registry_path: Path,
    verification_path: Path,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if status == MEMBERSHIP_STATUS_MISSING:
        rows.append(
            _issue_row(
                generated_at,
                row_number=0,
                ticker="",
                universe=config.universe,
                issue_type="MISSING_REQUIRED_FIELD",
                severity="HIGH",
                note="Staging file not found or unreadable.",
            )
        )
        return pd.DataFrame(rows, columns=STAGING_ISSUE_COLUMNS)

    if status == MEMBERSHIP_STATUS_INVALID_SCHEMA:
        missing = [field for field in PIT_REQUIRED_FIELDS if field not in frame.columns]
        for field in missing:
            rows.append(
                _issue_row(
                    generated_at,
                    row_number=0,
                    ticker="",
                    universe=config.universe,
                    issue_type="MISSING_REQUIRED_FIELD",
                    severity="HIGH",
                    note=f"Required column missing from staging schema: {field}.",
                )
            )
        return pd.DataFrame(rows, columns=STAGING_ISSUE_COLUMNS)

    registry = _load_source_registry(registry_path)
    local_tickers = set(load_universe_tickers(config.ticker_file or Path("data/tickers_sp500.txt")))
    seen_keys: set[tuple[str, ...]] = set()

    for index, row in frame.iterrows():
        row_number = int(index) + 2
        ticker = str(row.get("ticker", "")).strip().upper()
        universe = str(row.get("universe", "")).strip()
        source_value = row.get("source")
        source = "" if _field_is_blank(source_value) else str(source_value).strip()
        source_as_of = row.get("source_as_of_date")
        effective_from = row.get("effective_from")
        effective_to = row.get("effective_to")

        if _field_is_blank(ticker):
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "MISSING_REQUIRED_FIELD",
                    "HIGH",
                    "ticker is missing or blank.",
                )
            )
        elif ticker not in local_tickers:
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "TICKER_NOT_IN_LOCAL_UNIVERSE",
                    "MEDIUM",
                    "Ticker not present in configured local universe file.",
                )
            )

        if _field_is_blank(universe):
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "MISSING_REQUIRED_FIELD",
                    "HIGH",
                    "universe is missing or blank.",
                )
            )
        elif universe != config.universe:
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "UNKNOWN_UNIVERSE",
                    "MEDIUM",
                    f"Universe '{universe}' does not match configured universe '{config.universe}'.",
                )
            )

        if pd.isna(effective_from):
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "INVALID_DATE",
                    "HIGH",
                    "effective_from is missing or invalid.",
                )
            )
        if pd.isna(effective_to):
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "INVALID_DATE",
                    "HIGH",
                    "effective_to is missing or invalid.",
                )
            )
        if (
            not pd.isna(effective_from)
            and not pd.isna(effective_to)
            and effective_from > effective_to
        ):
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "INVALID_DATE_RANGE",
                    "HIGH",
                    "effective_from is after effective_to.",
                )
            )

        if _field_is_blank(source_value):
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "MISSING_SOURCE",
                    "HIGH",
                    "source metadata is missing or blank.",
                )
            )
        elif source.lower() in SYNTHETIC_SOURCE_MARKERS:
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "UNVERIFIED_SOURCE",
                    "HIGH",
                    "Synthetic/test source cannot be promoted to production.",
                )
            )
        elif registry is not None:
            if source not in registry:
                rows.append(
                    _issue_row(
                        generated_at,
                        row_number,
                        ticker,
                        universe,
                        "SOURCE_NOT_IN_REGISTRY",
                        "HIGH",
                        f"source '{source}' not found in source registry.",
                    )
                )
            else:
                registry_status = str(registry[source].get("verification_status", "")).upper()
                if registry_status not in VERIFIED_REGISTRY_STATUSES:
                    rows.append(
                        _issue_row(
                            generated_at,
                            row_number,
                            ticker,
                            universe,
                            "UNVERIFIED_SOURCE",
                            "HIGH",
                            f"Source registry verification_status={registry_status}.",
                        )
                    )

        if _field_is_blank(source_as_of):
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "MISSING_SOURCE_AS_OF_DATE",
                    "MEDIUM",
                    "source_as_of_date metadata is missing or blank.",
                )
            )

        dedupe_key = (
            ticker,
            universe,
            str(effective_from),
            str(effective_to),
            source,
        )
        if dedupe_key in seen_keys:
            rows.append(
                _issue_row(
                    generated_at,
                    row_number,
                    ticker,
                    universe,
                    "DUPLICATE_ROW",
                    "HIGH",
                    "Duplicate membership row detected.",
                )
            )
        seen_keys.add(dedupe_key)

    overlap_count = count_overlapping_membership_rows(frame)
    if overlap_count:
        rows.append(
            _issue_row(
                generated_at,
                0,
                "",
                config.universe,
                "OVERLAPPING_EFFECTIVE_RANGE",
                "HIGH",
                f"Detected {overlap_count} overlapping effective range(s) in staging file.",
            )
        )

    if registry is None and registry_path.exists() is False:
        rows.append(
            _issue_row(
                generated_at,
                0,
                "",
                config.universe,
                "UNVERIFIED_SOURCE",
                "LOW",
                "Source registry file not present; source verification cannot be completed.",
            )
        )

    if not verification_path.exists():
        rows.append(
            _issue_row(
                generated_at,
                0,
                "",
                config.universe,
                "UNVERIFIED_SOURCE",
                "MEDIUM",
                "Verification log file not present; manual verification evidence missing.",
            )
        )

    if not rows:
        rows.append(
            _issue_row(
                generated_at,
                0,
                "",
                config.universe,
                "MISSING_REQUIRED_FIELD",
                "LOW",
                "No staging issues detected.",
            )
        )
    return pd.DataFrame(rows, columns=STAGING_ISSUE_COLUMNS)


def build_source_audit(
    *,
    frame: pd.DataFrame,
    registry_path: Path,
    generated_at: str,
) -> pd.DataFrame:
    registry = _load_source_registry(registry_path)
    if registry is None:
        return pd.DataFrame(
            [
                {
                    "generated_at": generated_at,
                    "source_id": "",
                    "source_name": "",
                    "source_type": "",
                    "verification_status": "",
                    "referenced_row_count": 0,
                    "coverage_start": "",
                    "coverage_end": "",
                    "audit_status": "NOT_AVAILABLE",
                    "diagnostic_note": "Source registry file not available.",
                }
            ],
            columns=SOURCE_AUDIT_COLUMNS,
        )

    referenced: dict[str, int] = {}
    if not frame.empty and "source" in frame.columns:
        for source in frame["source"].dropna().astype(str).str.strip():
            if source:
                referenced[source] = referenced.get(source, 0) + 1

    rows: list[dict[str, object]] = []
    for source_id, meta in sorted(registry.items()):
        count = referenced.get(source_id, 0)
        verification_status = str(meta.get("verification_status", "")).upper()
        if count == 0:
            audit_status = "WARNING"
            note = "Source registered but not referenced by staging rows."
        elif verification_status == "VERIFIED":
            audit_status = "OK"
            note = "Verified source referenced by staging rows."
        elif verification_status == "PARTIALLY_VERIFIED":
            audit_status = "WARNING"
            note = "Partially verified source referenced by staging rows."
        elif verification_status == "REJECTED":
            audit_status = "BLOCKED"
            note = "Rejected source referenced by staging rows."
        else:
            audit_status = "BLOCKED"
            note = "Unverified source referenced by staging rows."
        rows.append(
            {
                "generated_at": generated_at,
                "source_id": source_id,
                "source_name": meta.get("source_name", ""),
                "source_type": meta.get("source_type", ""),
                "verification_status": verification_status,
                "referenced_row_count": count,
                "coverage_start": meta.get("coverage_start", ""),
                "coverage_end": meta.get("coverage_end", ""),
                "audit_status": audit_status,
                "diagnostic_note": note,
            }
        )

    for source_id, count in sorted(referenced.items()):
        if source_id in registry:
            continue
        rows.append(
            {
                "generated_at": generated_at,
                "source_id": source_id,
                "source_name": "",
                "source_type": "",
                "verification_status": "",
                "referenced_row_count": count,
                "coverage_start": "",
                "coverage_end": "",
                "audit_status": "BLOCKED",
                "diagnostic_note": "Referenced source_id missing from registry.",
            }
        )

    if not rows:
        rows.append(
            {
                "generated_at": generated_at,
                "source_id": "",
                "source_name": "",
                "source_type": "",
                "verification_status": "",
                "referenced_row_count": 0,
                "coverage_start": "",
                "coverage_end": "",
                "audit_status": "NOT_AVAILABLE",
                "diagnostic_note": "No source registry entries available.",
            }
        )
    return pd.DataFrame(rows, columns=SOURCE_AUDIT_COLUMNS)


def build_curation_report(
    *,
    generated_at: str,
    staging_path: Path,
    production_path: Path,
    registry_path: Path,
    verification_path: Path,
    frame: pd.DataFrame,
    status: str,
    messages: list[str],
    issues: pd.DataFrame,
    source_audit: pd.DataFrame,
) -> dict[str, object]:
    high_issues = int((issues["severity"] == "HIGH").sum()) if not issues.empty else 0
    blocking = sorted(
        {
            str(row["issue_type"])
            for _, row in issues.iterrows()
            if row["severity"] == "HIGH"
            and "No staging issues detected" not in str(row["diagnostic_note"])
            and "No staging file present" not in str(row["diagnostic_note"])
        }
    )
    warnings = sorted(
        {
            str(value)
            for value in issues.loc[issues["severity"].isin(["MEDIUM", "LOW"]), "issue_type"].unique()
        }
    )

    registry_available = registry_path.exists()
    verification_available = verification_path.exists()
    source_coverage_status = _source_coverage_status(source_audit)
    verification_summary = _verification_status_summary(source_audit, verification_path)

    readiness = _production_readiness_decision(
        status=status,
        high_issues=high_issues,
        registry_available=registry_available,
        verification_available=verification_available,
        source_audit=source_audit,
    )
    promotion_gate = _production_promotion_gate(
        status=status,
        readiness=readiness,
        high_issues=high_issues,
        source_audit=source_audit,
        verification_available=verification_available,
    )

    date_start = None
    date_end = None
    if status == MEMBERSHIP_STATUS_VALID and not frame.empty:
        date_start = _format_ts(frame["effective_from"].min())
        date_end = _format_ts(frame["effective_to"].max())

    return {
        "generated_at": generated_at,
        "staging_file": str(staging_path),
        "staging_status": readiness,
        "production_file_exists": production_path.exists(),
        "production_file_should_be_created": False,
        "schema_valid": status == MEMBERSHIP_STATUS_VALID,
        "row_count": int(len(frame)),
        "unique_ticker_count": int(frame["ticker"].nunique()) if status == MEMBERSHIP_STATUS_VALID else 0,
        "universe_count": int(frame["universe"].nunique()) if status == MEMBERSHIP_STATUS_VALID else 0,
        "date_coverage_start": date_start,
        "date_coverage_end": date_end,
        "source_registry_available": registry_available,
        "verification_log_available": verification_available,
        "source_coverage_status": source_coverage_status,
        "verification_status_summary": verification_summary,
        "blocking_issues": blocking,
        "warnings": warnings,
        "production_promotion_gate": promotion_gate,
        "required_manual_actions": _required_manual_actions(
            readiness=readiness,
            promotion_gate=promotion_gate,
            registry_available=registry_available,
            verification_available=verification_available,
            production_exists=production_path.exists(),
        ),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "Historical membership curation is data-acquisition workflow evidence only.",
            "Staging validation does not authorize paper, live, or broker integration.",
            "Production import requires explicit manual review; no automatic promotion.",
        ],
        "limitations": list(messages)
        + [
            "This step validates staging schema and source metadata; it does not reconstruct index history.",
            "PIT gate remains BLOCKED until validated production historical_membership.csv is imported.",
        ],
    }


def update_historical_membership_curation(
    config: ScoringConfig,
    generated_at: str,
) -> dict[str, Path]:
    curation = config.historical_membership_curation
    if not curation.enabled:
        return {}

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "historical_membership_curation_report": output_dir / curation.output_curation_report_file,
        "historical_membership_staging_issues": output_dir / curation.output_staging_issues_file,
        "historical_membership_source_audit": output_dir / curation.output_source_audit_file,
    }
    try:
        results = run_historical_membership_curation(
            config=config,
            curation=curation,
            generated_at=generated_at,
        )
        _write_json(paths["historical_membership_curation_report"], results["historical_membership_curation_report"])
        _write_csv(paths["historical_membership_staging_issues"], results["historical_membership_staging_issues"])
        _write_csv(paths["historical_membership_source_audit"], results["historical_membership_source_audit"])
    except Exception as exc:
        empty_report = {
            "generated_at": generated_at,
            "staging_file": curation.staging_file,
            "staging_status": "BLOCKED_BY_DATA_ISSUES",
            "production_file_exists": Path(curation.production_file).exists(),
            "production_file_should_be_created": False,
            "schema_valid": False,
            "production_promotion_gate": "BLOCKED",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
        _write_json(paths["historical_membership_curation_report"], empty_report)
        _write_csv(paths["historical_membership_staging_issues"], pd.DataFrame(columns=STAGING_ISSUE_COLUMNS))
        _write_csv(paths["historical_membership_source_audit"], pd.DataFrame(columns=SOURCE_AUDIT_COLUMNS))
    return paths


def _no_staging_result(
    *,
    generated_at: str,
    staging_path: Path,
    production_path: Path,
    registry_path: Path,
    verification_path: Path,
) -> dict[str, object]:
    report = {
        "generated_at": generated_at,
        "staging_file": str(staging_path),
        "staging_status": "NO_STAGING_DATA",
        "production_file_exists": production_path.exists(),
        "production_file_should_be_created": False,
        "schema_valid": False,
        "row_count": 0,
        "unique_ticker_count": 0,
        "universe_count": 0,
        "date_coverage_start": None,
        "date_coverage_end": None,
        "source_registry_available": registry_path.exists(),
        "verification_log_available": verification_path.exists(),
        "source_coverage_status": "NOT_AVAILABLE",
        "verification_status_summary": {"VERIFIED": 0, "NEEDS_REVIEW": 0, "REJECTED": 0, "UNVERIFIED": 0},
        "blocking_issues": [],
        "warnings": ["NO_STAGING_FILE"],
        "production_promotion_gate": "BLOCKED",
        "required_manual_actions": [
            "Prepare data/historical_membership.staging.csv from verified sources.",
            "Populate source registry and verification log before requesting production import review.",
        ],
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "No staging data is expected until verified membership rows are curated.",
        ],
        "limitations": [
            "Staging file not found; production historical_membership.csv must not be auto-created.",
            "PIT gate remains BLOCKED until validated production dataset is imported.",
        ],
    }
    issues = pd.DataFrame(
        [
            _issue_row(
                generated_at,
                0,
                "",
                "",
                "MISSING_REQUIRED_FIELD",
                "LOW",
                "No staging file present; awaiting curated membership data.",
            )
        ],
        columns=STAGING_ISSUE_COLUMNS,
    )
    audit = pd.DataFrame(
        [
            {
                "generated_at": generated_at,
                "source_id": "",
                "source_name": "",
                "source_type": "",
                "verification_status": "",
                "referenced_row_count": 0,
                "coverage_start": "",
                "coverage_end": "",
                "audit_status": "NOT_AVAILABLE",
                "diagnostic_note": "No staging data available for source audit.",
            }
        ],
        columns=SOURCE_AUDIT_COLUMNS,
    )
    return {
        "historical_membership_curation_report": report,
        "historical_membership_staging_issues": issues,
        "historical_membership_source_audit": audit,
    }


def _production_readiness_decision(
    *,
    status: str,
    high_issues: int,
    registry_available: bool,
    verification_available: bool,
    source_audit: pd.DataFrame,
) -> str:
    if status == MEMBERSHIP_STATUS_MISSING:
        return "NO_STAGING_DATA"
    if status == MEMBERSHIP_STATUS_INVALID_SCHEMA:
        return "INVALID_SCHEMA"
    if high_issues:
        return "BLOCKED_BY_DATA_ISSUES"
    if not registry_available or not verification_available:
        return "NEEDS_SOURCE_VERIFICATION"
    if not source_audit.empty and (source_audit["audit_status"] == "BLOCKED").any():
        return "NEEDS_SOURCE_VERIFICATION"
    return "READY_FOR_MANUAL_REVIEW"


def _production_promotion_gate(
    *,
    status: str,
    readiness: str,
    high_issues: int,
    source_audit: pd.DataFrame,
    verification_available: bool,
) -> str:
    if status in {MEMBERSHIP_STATUS_MISSING, MEMBERSHIP_STATUS_INVALID_SCHEMA}:
        return "BLOCKED"
    if readiness in {"NO_STAGING_DATA", "INVALID_SCHEMA", "BLOCKED_BY_DATA_ISSUES"}:
        return "BLOCKED"
    if readiness == "NEEDS_SOURCE_VERIFICATION":
        return "BLOCKED"
    if high_issues:
        return "BLOCKED"
    if not verification_available:
        return "READY_FOR_MANUAL_REVIEW"
    if not source_audit.empty and (source_audit["audit_status"] == "BLOCKED").any():
        return "READY_FOR_MANUAL_REVIEW"
    verified_rows = int((source_audit["audit_status"] == "OK").sum()) if not source_audit.empty else 0
    referenced_rows = int(source_audit["referenced_row_count"].sum()) if not source_audit.empty else 0
    if verified_rows > 0 and referenced_rows > 0 and (source_audit["audit_status"] != "BLOCKED").all():
        return "READY_FOR_VALIDATED_IMPORT"
    return "READY_FOR_MANUAL_REVIEW"


def _source_coverage_status(source_audit: pd.DataFrame) -> str:
    if source_audit.empty:
        return "NOT_AVAILABLE"
    if (source_audit["audit_status"] == "BLOCKED").any():
        return "BLOCKED"
    if (source_audit["audit_status"] == "WARNING").any():
        return "WARNING"
    if (source_audit["audit_status"] == "OK").any():
        return "OK"
    return "NOT_AVAILABLE"


def _verification_status_summary(source_audit: pd.DataFrame, verification_path: Path) -> dict[str, int]:
    summary = {"VERIFIED": 0, "NEEDS_REVIEW": 0, "REJECTED": 0, "UNVERIFIED": 0}
    if verification_path.exists():
        try:
            log = pd.read_csv(verification_path)
            if "verification_status" in log.columns:
                for status, count in log["verification_status"].astype(str).str.upper().value_counts().items():
                    if status in summary:
                        summary[status] = int(count)
                    elif status == "NEEDS_REVIEW":
                        summary["NEEDS_REVIEW"] = int(count)
        except (OSError, pd.errors.ParserError, ValueError):
            pass
    elif not source_audit.empty and "verification_status" in source_audit.columns:
        for status, count in source_audit["verification_status"].astype(str).str.upper().value_counts().items():
            if status in {"VERIFIED", "PARTIALLY_VERIFIED"}:
                summary["VERIFIED"] += int(count)
            elif status == "REJECTED":
                summary["REJECTED"] += int(count)
            else:
                summary["UNVERIFIED"] += int(count)
    return summary


def _required_manual_actions(
    *,
    readiness: str,
    promotion_gate: str,
    registry_available: bool,
    verification_available: bool,
    production_exists: bool,
) -> list[str]:
    actions: list[str] = []
    if readiness == "NO_STAGING_DATA":
        actions.append("Curate verified membership rows into historical_membership.staging.csv.")
    if not registry_available:
        actions.append("Create data/historical_membership_sources.csv from the source registry template.")
    if not verification_available:
        actions.append("Maintain data/historical_membership_verification_log.csv for manual verification evidence.")
    if readiness == "INVALID_SCHEMA":
        actions.append("Fix staging schema to match required production columns before re-validation.")
    if readiness == "BLOCKED_BY_DATA_ISSUES":
        actions.append("Resolve HIGH severity staging issues before requesting production import review.")
    if promotion_gate == "READY_FOR_MANUAL_REVIEW":
        actions.append("Perform manual review of staging rows, sources, and verification log.")
    if promotion_gate == "READY_FOR_VALIDATED_IMPORT":
        actions.append(
            "After manual approval, copy validated staging file to data/historical_membership.csv; "
            "do not auto-promote."
        )
    if production_exists:
        actions.append("Re-run PIT coverage validation after any production membership update.")
    return actions


def _load_source_registry(path: Path) -> dict[str, dict[str, object]] | None:
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, ValueError):
        return None
    if frame.empty:
        return {}
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing = [field for field in SOURCE_REGISTRY_REQUIRED if field not in frame.columns]
    if missing:
        return None
    registry: dict[str, dict[str, object]] = {}
    for _, row in frame.iterrows():
        source_id = str(row.get("source_id", "")).strip()
        if not source_id or source_id.startswith("#"):
            continue
        registry[source_id] = {column: row.get(column, "") for column in frame.columns}
    return registry


def _issue_row(
    generated_at: str,
    row_number: int,
    ticker: str,
    universe: str,
    issue_type: str,
    severity: str,
    note: str,
) -> dict[str, object]:
    return {
        "generated_at": generated_at,
        "row_number": row_number,
        "ticker": ticker,
        "universe": universe,
        "issue_type": issue_type,
        "severity": severity,
        "diagnostic_note": note,
    }


def _field_is_blank(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def _format_ts(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return pd.Timestamp(value).date().isoformat()


def _write_template_csv(
    path: Path,
    columns: list[str],
    example_row: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [example_row] if example_row else []
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
