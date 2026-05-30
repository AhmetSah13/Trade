from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .config import HistoricalMembershipBatchConfig, ScoringConfig
from .historical_membership_work_queue import COLLECTION_QUEUE_COLUMNS
from .pit_membership import PIT_REQUIRED_FIELDS
from .score_return_validation import INTERPRETATION_GUARDRAILS

STAGING_COLUMNS = list(PIT_REQUIRED_FIELDS)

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

REQUIRED_RECORDS_COLUMNS = [
    "generated_at",
    "batch_id",
    "ticker",
    "universe",
    "required_coverage_start",
    "required_coverage_end",
    "replay_date_count",
    "priority",
    "sector",
    "required_action",
    "staging_template_row_hint",
    "source_metadata_required",
    "verification_required",
    "diagnostic_note",
]

CHECKLIST_COLUMNS = [
    "generated_at",
    "batch_id",
    "ticker",
    "checklist_item",
    "required",
    "status",
    "diagnostic_note",
]

CHECKLIST_ITEMS = (
    "Confirm ticker membership interval",
    "Confirm effective_from date",
    "Confirm effective_to date or current membership",
    "Record source name",
    "Record source type",
    "Record source_as_of_date",
    "Record license_or_usage note",
    "Create verification log row",
    "Verify no overlapping interval",
    "Verify ticker belongs to local universe",
)

DATE_LIKE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

DO_NOT_DO_NEXT = [
    "Do not treat batch templates as verified historical membership data.",
    "Do not auto-create production data/historical_membership.csv from batch templates.",
    "Do not enable paper, live, or broker integration from batch preparation outputs.",
    "Do not fabricate membership effective dates without source verification.",
]


def run_historical_membership_batch(
    *,
    config: ScoringConfig,
    batch: HistoricalMembershipBatchConfig,
    generated_at: str,
) -> dict[str, object]:
    queue_path = _resolve_output_path(config, batch.collection_queue_file)
    queue_df = _load_collection_queue(queue_path)
    target_tickers = tuple(str(ticker).upper() for ticker in batch.target_tickers)

    if queue_df is None:
        return _missing_queue_result(config=config, batch=batch, generated_at=generated_at)

    coverage = _coverage_window_for_targets(queue_df, target_tickers)
    required_records = build_required_records(
        generated_at=generated_at,
        batch=batch,
        config=config,
        queue_df=queue_df,
        target_tickers=target_tickers,
    )
    checklist = build_verification_checklist(
        generated_at=generated_at,
        batch=batch,
        target_tickers=target_tickers,
        universe=config.universe,
    )
    templates = write_batch_templates(
        batch=batch,
        config=config,
        target_tickers=target_tickers,
        coverage=coverage,
    )
    plan = build_batch_plan(
        generated_at=generated_at,
        batch=batch,
        config=config,
        target_tickers=target_tickers,
        coverage=coverage,
        templates=templates,
        queue_available=True,
    )
    return {
        "historical_membership_batch1_plan": plan,
        "historical_membership_batch1_required_records": required_records,
        "historical_membership_batch1_verification_checklist": checklist,
    }


def build_required_records(
    *,
    generated_at: str,
    batch: HistoricalMembershipBatchConfig,
    config: ScoringConfig,
    queue_df: pd.DataFrame,
    target_tickers: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for ticker in target_tickers:
        matches = queue_df[queue_df["ticker"].astype(str).str.upper() == ticker]
        if matches.empty:
            rows.append(
                {
                    "generated_at": generated_at,
                    "batch_id": batch.batch_id,
                    "ticker": ticker,
                    "universe": config.universe,
                    "required_coverage_start": "",
                    "required_coverage_end": "",
                    "replay_date_count": 0,
                    "priority": "HIGH",
                    "sector": "unknown",
                    "required_action": "COLLECT_MEMBERSHIP_INTERVAL",
                    "staging_template_row_hint": (
                        f"{ticker},TODO_VERIFY,TODO_VERIFY_OR_CURRENT,{config.universe},"
                        "TODO_SOURCE_ID,TODO_VERIFY,Primary observation batch1 row"
                    ),
                    "source_metadata_required": "yes",
                    "verification_required": "yes",
                    "diagnostic_note": "Ticker missing from collection queue; add manually from universe list.",
                }
            )
            continue
        row = matches.iloc[0]
        rows.append(
            {
                "generated_at": generated_at,
                "batch_id": batch.batch_id,
                "ticker": ticker,
                "universe": str(row.get("universe", config.universe)),
                "required_coverage_start": str(row.get("required_coverage_start", "")),
                "required_coverage_end": str(row.get("required_coverage_end", "")),
                "replay_date_count": int(row.get("replay_date_count", 0) or 0),
                "priority": str(row.get("priority", "HIGH")),
                "sector": str(row.get("sector", "unknown")),
                "required_action": str(row.get("required_action", "COLLECT_MEMBERSHIP_INTERVAL")),
                "staging_template_row_hint": str(row.get("suggested_record_shape", ""))
                + f" | example: {ticker},TODO_VERIFY,TODO_VERIFY_OR_CURRENT,{config.universe},TODO_SOURCE_ID,TODO_VERIFY,batch1",
                "source_metadata_required": "yes",
                "verification_required": "yes",
                "diagnostic_note": str(row.get("diagnostic_note", "")),
            }
        )
    return pd.DataFrame(rows, columns=REQUIRED_RECORDS_COLUMNS)


def build_verification_checklist(
    *,
    generated_at: str,
    batch: HistoricalMembershipBatchConfig,
    target_tickers: tuple[str, ...],
    universe: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for ticker in target_tickers:
        for item in CHECKLIST_ITEMS:
            rows.append(
                {
                    "generated_at": generated_at,
                    "batch_id": batch.batch_id,
                    "ticker": ticker,
                    "checklist_item": item,
                    "required": "yes",
                    "status": "PENDING",
                    "diagnostic_note": "Complete after manual source verification.",
                }
            )
    if not rows:
        rows.append(
            {
                "generated_at": generated_at,
                "batch_id": batch.batch_id,
                "ticker": "",
                "checklist_item": "Define target tickers",
                "required": "yes",
                "status": "PENDING",
                "diagnostic_note": f"No target tickers configured for universe={universe}.",
            }
        )
    return pd.DataFrame(rows, columns=CHECKLIST_COLUMNS)


def write_batch_templates(
    *,
    batch: HistoricalMembershipBatchConfig,
    config: ScoringConfig,
    target_tickers: tuple[str, ...],
    coverage: dict[str, str],
) -> dict[str, Path]:
    staging_path = Path(batch.staging_template_file)
    source_path = Path(batch.source_registry_template_file)
    verification_path = Path(batch.verification_log_template_file)

    staging_rows = []
    for ticker in target_tickers:
        staging_rows.append(
            {
                "ticker": ticker,
                "effective_from": "TODO_VERIFY",
                "effective_to": "TODO_VERIFY_OR_CURRENT",
                "universe": config.universe,
                "source": f"TODO_SOURCE_{ticker}",
                "source_as_of_date": "TODO_VERIFY",
                "notes": (
                    f"Batch1 primary observation placeholder for {ticker}; "
                    f"replace TODO fields after manual verification. "
                    f"Replay window hint: {coverage.get('start', '')} to {coverage.get('end', '')}."
                ),
            }
        )
    pd.DataFrame(staging_rows, columns=STAGING_COLUMNS).to_csv(staging_path, index=False)

    source_rows = []
    for ticker in target_tickers:
        source_rows.append(
            {
                "source_id": f"TODO_SOURCE_{ticker}",
                "source_name": "TODO_VERIFY_SOURCE_NAME",
                "source_type": "unknown",
                "coverage_start": "TODO_VERIFY",
                "coverage_end": "TODO_VERIFY_OR_CURRENT",
                "universe": config.universe,
                "retrieval_method": "manual",
                "license_or_usage_note": "TODO_DOCUMENT_LICENSE_OR_USAGE",
                "verification_status": "UNVERIFIED",
                "notes": f"Batch1 source registry placeholder for {ticker}; verify before staging import.",
            }
        )
    pd.DataFrame(source_rows, columns=SOURCE_REGISTRY_COLUMNS).to_csv(source_path, index=False)

    verification_rows = []
    for ticker in target_tickers:
        verification_rows.append(
            {
                "verification_id": f"batch1_{ticker}_001",
                "ticker": ticker,
                "universe": config.universe,
                "effective_from": "TODO_VERIFY",
                "effective_to": "TODO_VERIFY_OR_CURRENT",
                "source_id": f"TODO_SOURCE_{ticker}",
                "verified_by": "TODO_ASSIGN_REVIEWER",
                "verification_date": "TODO_VERIFY",
                "verification_method": "manual",
                "verification_status": "NEEDS_REVIEW",
                "issue_notes": "Batch1 verification pending; do not treat as production-ready.",
            }
        )
    pd.DataFrame(verification_rows, columns=VERIFICATION_LOG_COLUMNS).to_csv(verification_path, index=False)

    return {
        "staging_template": staging_path,
        "source_registry_template": source_path,
        "verification_log_template": verification_path,
    }


def build_batch_plan(
    *,
    generated_at: str,
    batch: HistoricalMembershipBatchConfig,
    config: ScoringConfig,
    target_tickers: tuple[str, ...],
    coverage: dict[str, str],
    templates: dict[str, Path],
    queue_available: bool,
) -> dict[str, object]:
    pit_status = _load_pit_status(config.output_dir)
    return {
        "generated_at": generated_at,
        "batch_id": batch.batch_id,
        "batch_status": "READY_FOR_MANUAL_COLLECTION",
        "target_tickers": list(target_tickers),
        "purpose": (
            "First manual collection batch for primary observation tickers "
            "to support verified historical membership staging."
        ),
        "required_coverage_window": coverage,
        "collection_queue_available": queue_available,
        "required_files_to_fill": [
            str(templates["staging_template"]),
            str(templates["source_registry_template"]),
            str(templates["verification_log_template"]),
            batch.collection_doc_file,
        ],
        "generated_templates": {key: str(path) for key, path in templates.items()},
        "required_manual_steps": [
            "Replace all TODO_* fields in batch templates with verified values from primary sources.",
            "Complete verification checklist for each target ticker.",
            "Merge verified rows into data/historical_membership.staging.csv (manual copy).",
            "Populate data/historical_membership_sources.csv and verification log from verified metadata.",
            "Run staging validation via stock scoring export; do not auto-promote to production.",
        ],
        "validation_command_after_fill": (
            "venv\\Scripts\\python.exe -m src.stock_scoring.runner --config configs\\stock_scoring.yaml"
        ),
        "promotion_policy": {
            "batch_template_creates_production_dataset": False,
            "staging_rows_must_be_manually_verified": True,
            "staging_validation_must_pass": True,
            "production_import_is_manual_and_separate": True,
            "pit_coverage_must_be_rerun_after_import": True,
        },
        "pit_gate_impact": {
            "current_pit_gate_status": pit_status.get("pit_gate_status", "BLOCKED"),
            "current_survivorship_risk_status": pit_status.get("survivorship_risk_status", "NOT_CONTROLLED"),
            "batch_does_not_unlock_pit_gate": True,
            "paper_readiness_impact": "still_not_paper_ready",
        },
        "do_not_do_next": DO_NOT_DO_NEXT,
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "Batch templates are fill-in worksheets only; not verified membership data.",
            "Batch readiness does not authorize paper, live, or broker integration.",
        ],
        "limitations": [
            "No membership effective dates are asserted in batch templates.",
            "Production historical_membership.csv is not created by this batch step.",
        ],
    }


def update_historical_membership_batch(
    config: ScoringConfig,
    generated_at: str,
) -> dict[str, Path]:
    batch = config.historical_membership_batch
    if not batch.enabled:
        return {}

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "historical_membership_batch1_plan": output_dir / batch.output_plan_file,
        "historical_membership_batch1_required_records": output_dir / batch.output_required_records_file,
        "historical_membership_batch1_verification_checklist": output_dir
        / batch.output_verification_checklist_file,
    }
    try:
        results = run_historical_membership_batch(
            config=config,
            batch=batch,
            generated_at=generated_at,
        )
        _write_json(paths["historical_membership_batch1_plan"], results["historical_membership_batch1_plan"])
        _write_csv(
            paths["historical_membership_batch1_required_records"],
            results["historical_membership_batch1_required_records"],
        )
        _write_csv(
            paths["historical_membership_batch1_verification_checklist"],
            results["historical_membership_batch1_verification_checklist"],
        )
    except Exception as exc:
        skip_plan = {
            "generated_at": generated_at,
            "batch_id": batch.batch_id,
            "batch_status": "COLLECTION_QUEUE_MISSING",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "pit_gate_impact": {"batch_does_not_unlock_pit_gate": True},
        }
        _write_json(paths["historical_membership_batch1_plan"], skip_plan)
        _write_csv(paths["historical_membership_batch1_required_records"], pd.DataFrame(columns=REQUIRED_RECORDS_COLUMNS))
        _write_csv(
            paths["historical_membership_batch1_verification_checklist"],
            pd.DataFrame(columns=CHECKLIST_COLUMNS),
        )
    return paths


def template_has_fabricated_dates(path: Path) -> bool:
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    date_columns = ("effective_from", "effective_to", "coverage_start", "coverage_end", "source_as_of_date", "verification_date")
    for column in date_columns:
        if column not in frame.columns:
            continue
        for value in frame[column].dropna().astype(str):
            cleaned = value.strip()
            if cleaned.startswith("TODO"):
                continue
            if DATE_LIKE_PATTERN.match(cleaned):
                return True
    return False


def _missing_queue_result(
    *,
    config: ScoringConfig,
    batch: HistoricalMembershipBatchConfig,
    generated_at: str,
) -> dict[str, object]:
    target_tickers = tuple(str(ticker).upper() for ticker in batch.target_tickers)
    templates = write_batch_templates(
        batch=batch,
        config=config,
        target_tickers=target_tickers,
        coverage={"start": "", "end": ""},
    )
    plan = build_batch_plan(
        generated_at=generated_at,
        batch=batch,
        config=config,
        target_tickers=target_tickers,
        coverage={"start": "", "end": ""},
        templates=templates,
        queue_available=False,
    )
    plan["batch_status"] = "COLLECTION_QUEUE_MISSING"
    plan["limitations"] = list(plan.get("limitations", [])) + [
        "Collection queue file missing; required records derived from configured target tickers only.",
    ]
    required = build_required_records(
        generated_at=generated_at,
        batch=batch,
        config=config,
        queue_df=pd.DataFrame(columns=COLLECTION_QUEUE_COLUMNS),
        target_tickers=target_tickers,
    )
    checklist = build_verification_checklist(
        generated_at=generated_at,
        batch=batch,
        target_tickers=target_tickers,
        universe=config.universe,
    )
    return {
        "historical_membership_batch1_plan": plan,
        "historical_membership_batch1_required_records": required,
        "historical_membership_batch1_verification_checklist": checklist,
    }


def _load_collection_queue(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, ValueError):
        return None
    if frame.empty or "ticker" not in frame.columns:
        return None
    return frame


def _coverage_window_for_targets(queue_df: pd.DataFrame, target_tickers: tuple[str, ...]) -> dict[str, str]:
    subset = queue_df[queue_df["ticker"].astype(str).str.upper().isin(target_tickers)]
    if subset.empty:
        return {"start": "", "end": ""}
    starts = [str(value) for value in subset.get("required_coverage_start", pd.Series(dtype=str)).dropna() if str(value)]
    ends = [str(value) for value in subset.get("required_coverage_end", pd.Series(dtype=str)).dropna() if str(value)]
    return {
        "start": min(starts) if starts else "",
        "end": max(ends) if ends else "",
    }


def _resolve_output_path(config: ScoringConfig, path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    candidate = config.output_dir / path.name
    if candidate.exists():
        return candidate
    if path.exists():
        return path
    return config.output_dir / path.name


def _load_pit_status(output_dir: Path) -> dict[str, str]:
    path = output_dir / "pit_readiness_report.json"
    if not path.exists():
        return {}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        "pit_gate_status": str(report.get("pit_gate_status", "BLOCKED")),
        "survivorship_risk_status": str(report.get("survivorship_risk_status", "NOT_CONTROLLED")),
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
