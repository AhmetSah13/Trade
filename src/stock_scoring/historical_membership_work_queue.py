from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import HistoricalMembershipWorkQueueConfig, ScoringConfig
from .historical_membership_curation import (
    SOURCE_REGISTRY_REQUIRED,
    build_source_audit,
    run_historical_membership_curation,
)
from .pit_membership import (
    MEMBERSHIP_STATUS_VALID,
    compute_replay_dates,
    load_historical_membership_file,
    ticker_active_on_date,
)
from .score_return_validation import INTERPRETATION_GUARDRAILS
from .sector_mapping import load_sector_map, load_universe_tickers

COLLECTION_QUEUE_COLUMNS = [
    "generated_at",
    "ticker",
    "universe",
    "required_coverage_start",
    "required_coverage_end",
    "replay_date_count",
    "missing_replay_date_count",
    "priority",
    "sector",
    "current_membership_status",
    "required_action",
    "suggested_record_shape",
    "diagnostic_note",
]

SOURCE_REVIEW_QUEUE_COLUMNS = [
    "generated_at",
    "source_id",
    "source_name",
    "source_type",
    "universe",
    "coverage_start",
    "coverage_end",
    "verification_status",
    "referenced_row_count",
    "missing_metadata_fields",
    "required_action",
    "diagnostic_note",
]

STAGING_SUMMARY_COLUMNS = [
    "generated_at",
    "staging_file",
    "staging_status",
    "row_count",
    "valid_row_count",
    "invalid_row_count",
    "source_registry_available",
    "verification_log_available",
    "production_promotion_gate",
    "blocking_issue_count",
    "warning_count",
    "next_action",
]

DEFAULT_PRIMARY_OBSERVATION = ("MU", "AMD", "INTC", "QCOM", "CSCO")
SUGGESTED_RECORD_SHAPE = "ticker,effective_from,effective_to,universe,source,source_as_of_date,notes"

DO_NOT_DO_NEXT = [
    "Do not treat collection work queue as paper-ready or live-ready authorization.",
    "Do not auto-promote staging data to production historical_membership.csv.",
    "Do not enable broker integration from work queue outputs alone.",
    "Do not use synthetic or unverified membership rows to unlock PIT gate.",
]


def run_historical_membership_work_queue(
    *,
    config: ScoringConfig,
    work_queue: HistoricalMembershipWorkQueueConfig,
    generated_at: str,
) -> dict[str, object]:
    replay_dates, replay_ticker_counts = _load_replay_context(config, work_queue)
    primary_tickers, primary_source = _load_primary_observation_tickers(config, work_queue)
    coverage_start = replay_dates[0] if replay_dates else ""
    coverage_end = replay_dates[-1] if replay_dates else ""

    staging_path = Path(work_queue.staging_file)
    staging_frame, staging_status, _ = load_historical_membership_file(staging_path)
    universe_tickers = load_universe_tickers(
        config.ticker_file or Path(work_queue.universe_file)
    )
    sector_map = load_sector_map(Path(work_queue.ticker_categories_file))

    curation_results = run_historical_membership_curation(
        config=config,
        curation=config.historical_membership_curation,
        generated_at=generated_at,
    )
    curation_report = curation_results["historical_membership_curation_report"]
    if not isinstance(curation_report, dict):
        curation_report = {}

    collection_queue = build_collection_queue(
        generated_at=generated_at,
        config=config,
        universe_tickers=universe_tickers,
        replay_dates=replay_dates,
        replay_ticker_counts=replay_ticker_counts,
        primary_tickers=primary_tickers,
        primary_source=primary_source,
        staging_frame=staging_frame,
        staging_status=staging_status,
        coverage_start=coverage_start,
        coverage_end=coverage_end,
        sector_map=sector_map,
    )
    source_review = build_source_review_queue(
        generated_at=generated_at,
        config=config,
        work_queue=work_queue,
        staging_frame=staging_frame if staging_status == MEMBERSHIP_STATUS_VALID else pd.DataFrame(),
    )
    staging_summary = build_staging_validation_summary(
        generated_at=generated_at,
        curation_report=curation_report,
        curation_issues=curation_results.get("historical_membership_staging_issues"),
    )
    report = build_work_queue_report(
        generated_at=generated_at,
        config=config,
        work_queue=work_queue,
        collection_queue=collection_queue,
        source_review=source_review,
        staging_summary=staging_summary,
        primary_tickers=primary_tickers,
        primary_source=primary_source,
        replay_dates=replay_dates,
        universe_ticker_count=len(universe_tickers),
        curation_report=curation_report,
    )
    return {
        "historical_membership_collection_queue": collection_queue,
        "historical_membership_source_review_queue": source_review,
        "historical_membership_staging_validation_summary": staging_summary,
        "historical_membership_work_queue_report": report,
    }


def build_collection_queue(
    *,
    generated_at: str,
    config: ScoringConfig,
    universe_tickers: list[str],
    replay_dates: list[str],
    replay_ticker_counts: dict[str, int],
    primary_tickers: tuple[str, ...],
    primary_source: str,
    staging_frame: pd.DataFrame,
    staging_status: str,
    coverage_start: str,
    coverage_end: str,
    sector_map: dict[str, str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    max_replay_count = max(replay_ticker_counts.values()) if replay_ticker_counts else 0
    staging_rows = staging_frame
    if staging_status == MEMBERSHIP_STATUS_VALID and not staging_rows.empty:
        staging_rows = staging_rows[staging_rows["universe"] == config.universe]
        if staging_rows.empty:
            staging_rows = staging_frame

    for ticker in universe_tickers:
        ticker_upper = ticker.upper()
        missing_dates = replay_dates
        membership_status = "MISSING"
        required_action = "COLLECT_MEMBERSHIP_INTERVAL"

        if staging_status == MEMBERSHIP_STATUS_VALID and not staging_rows.empty:
            ticker_rows = staging_rows[staging_rows["ticker"] == ticker_upper]
            if not ticker_rows.empty:
                covered = [
                    date_str
                    for date_str in replay_dates
                    if ticker_active_on_date(
                        staging_rows, ticker_upper, config.universe, pd.Timestamp(date_str)
                    )
                ]
                missing_dates = [date_str for date_str in replay_dates if date_str not in covered]
                if not missing_dates and replay_dates:
                    membership_status = "OK"
                    required_action = "NO_ACTION_IF_ALREADY_VERIFIED"
                elif covered:
                    membership_status = "PARTIAL"
                    required_action = "VERIFY_EXISTING_STAGING_ROW"
                else:
                    membership_status = "INVALID"
                    required_action = "COLLECT_MEMBERSHIP_INTERVAL"

        priority = _collection_priority(
            ticker=ticker_upper,
            primary_tickers=primary_tickers,
            replay_count=replay_ticker_counts.get(ticker_upper, 0),
            max_replay_count=max_replay_count,
            membership_status=membership_status,
        )
        if membership_status == "OK":
            priority = "LOW"

        rows.append(
            {
                "generated_at": generated_at,
                "ticker": ticker_upper,
                "universe": config.universe,
                "required_coverage_start": coverage_start,
                "required_coverage_end": coverage_end,
                "replay_date_count": len(replay_dates),
                "missing_replay_date_count": len(missing_dates),
                "priority": priority,
                "sector": sector_map.get(ticker_upper, "unknown"),
                "current_membership_status": membership_status,
                "required_action": required_action,
                "suggested_record_shape": SUGGESTED_RECORD_SHAPE,
                "diagnostic_note": _collection_note(
                    membership_status=membership_status,
                    primary_source=primary_source,
                    ticker=ticker_upper,
                    primary_tickers=primary_tickers,
                ),
            }
        )
    return pd.DataFrame(rows, columns=COLLECTION_QUEUE_COLUMNS)


def build_source_review_queue(
    *,
    generated_at: str,
    config: ScoringConfig,
    work_queue: HistoricalMembershipWorkQueueConfig,
    staging_frame: pd.DataFrame,
) -> pd.DataFrame:
    registry_path = Path(work_queue.source_registry_file)
    if not registry_path.exists():
        return pd.DataFrame(
            [
                {
                    "generated_at": generated_at,
                    "source_id": "",
                    "source_name": "",
                    "source_type": "",
                    "universe": config.universe,
                    "coverage_start": "",
                    "coverage_end": "",
                    "verification_status": "",
                    "referenced_row_count": 0,
                    "missing_metadata_fields": "source_registry_file",
                    "required_action": "CREATE_SOURCE_REGISTRY",
                    "diagnostic_note": "EMPTY_SOURCE_REGISTRY",
                }
            ],
            columns=SOURCE_REVIEW_QUEUE_COLUMNS,
        )

    audit = build_source_audit(
        frame=staging_frame,
        registry_path=registry_path,
        generated_at=generated_at,
    )
    rows: list[dict[str, object]] = []
    try:
        registry = pd.read_csv(registry_path)
        registry.columns = [str(column).strip().lower() for column in registry.columns]
    except (OSError, pd.errors.ParserError, ValueError):
        registry = pd.DataFrame()

    for _, audit_row in audit.iterrows():
        source_id = str(audit_row.get("source_id", "")).strip()
        if not source_id:
            continue
        missing_fields: list[str] = []
        registry_row = pd.DataFrame()
        if not registry.empty and "source_id" in registry.columns:
            matches = registry[registry["source_id"].astype(str).str.strip() == source_id]
            if not matches.empty:
                registry_row = matches.iloc[0]
            else:
                missing_fields.append("source_id")
        for field in SOURCE_REGISTRY_REQUIRED:
            if registry_row.empty or _field_is_blank(registry_row.get(field)):
                missing_fields.append(field)
        if "license_or_usage_note" in registry.columns and not registry_row.empty:
            if _field_is_blank(registry_row.get("license_or_usage_note")):
                missing_fields.append("license_or_usage_note")

        verification_status = str(audit_row.get("verification_status", "")).upper()
        required_action = _source_required_action(
            audit_status=str(audit_row.get("audit_status", "")),
            verification_status=verification_status,
            missing_fields=missing_fields,
            referenced_count=int(audit_row.get("referenced_row_count", 0) or 0),
        )
        rows.append(
            {
                "generated_at": generated_at,
                "source_id": source_id,
                "source_name": audit_row.get("source_name", ""),
                "source_type": audit_row.get("source_type", ""),
                "universe": config.universe,
                "coverage_start": audit_row.get("coverage_start", ""),
                "coverage_end": audit_row.get("coverage_end", ""),
                "verification_status": verification_status,
                "referenced_row_count": int(audit_row.get("referenced_row_count", 0) or 0),
                "missing_metadata_fields": ";".join(missing_fields),
                "required_action": required_action,
                "diagnostic_note": str(audit_row.get("diagnostic_note", "")),
            }
        )

    if not rows:
        return pd.DataFrame(
            [
                {
                    "generated_at": generated_at,
                    "source_id": "",
                    "source_name": "",
                    "source_type": "",
                    "universe": config.universe,
                    "coverage_start": "",
                    "coverage_end": "",
                    "verification_status": "NOT_AVAILABLE",
                    "referenced_row_count": 0,
                    "missing_metadata_fields": "",
                    "required_action": "POPULATE_SOURCE_REGISTRY",
                    "diagnostic_note": "Source registry exists but contains no reviewable entries.",
                }
            ],
            columns=SOURCE_REVIEW_QUEUE_COLUMNS,
        )
    return pd.DataFrame(rows, columns=SOURCE_REVIEW_QUEUE_COLUMNS)


def build_staging_validation_summary(
    *,
    generated_at: str,
    curation_report: dict[str, object],
    curation_issues: object,
) -> pd.DataFrame:
    issues_df = curation_issues if isinstance(curation_issues, pd.DataFrame) else pd.DataFrame()
    high_count = int((issues_df["severity"] == "HIGH").sum()) if not issues_df.empty else 0
    warn_count = int((issues_df["severity"].isin(["MEDIUM", "LOW"])).sum()) if not issues_df.empty else 0
    row_count = int(curation_report.get("row_count", 0) or 0)
    invalid_count = high_count if row_count else 0
    valid_count = max(row_count - invalid_count, 0) if row_count else 0
    staging_status = str(curation_report.get("staging_status", "NO_STAGING_DATA"))
    next_action = _staging_next_action(staging_status, curation_report)
    return pd.DataFrame(
        [
            {
                "generated_at": generated_at,
                "staging_file": curation_report.get("staging_file", ""),
                "staging_status": staging_status,
                "row_count": row_count,
                "valid_row_count": valid_count,
                "invalid_row_count": invalid_count,
                "source_registry_available": bool(curation_report.get("source_registry_available")),
                "verification_log_available": bool(curation_report.get("verification_log_available")),
                "production_promotion_gate": curation_report.get("production_promotion_gate", "BLOCKED"),
                "blocking_issue_count": len(curation_report.get("blocking_issues", []) or []),
                "warning_count": warn_count,
                "next_action": next_action,
            }
        ],
        columns=STAGING_SUMMARY_COLUMNS,
    )


def build_work_queue_report(
    *,
    generated_at: str,
    config: ScoringConfig,
    work_queue: HistoricalMembershipWorkQueueConfig,
    collection_queue: pd.DataFrame,
    source_review: pd.DataFrame,
    staging_summary: pd.DataFrame,
    primary_tickers: tuple[str, ...],
    primary_source: str,
    replay_dates: list[str],
    universe_ticker_count: int,
    curation_report: dict[str, object],
) -> dict[str, object]:
    pit_status = _load_pit_status(config.output_dir)
    high_count = int((collection_queue["priority"] == "HIGH").sum()) if not collection_queue.empty else 0
    medium_count = int((collection_queue["priority"] == "MEDIUM").sum()) if not collection_queue.empty else 0
    low_count = int((collection_queue["priority"] == "LOW").sum()) if not collection_queue.empty else 0

    primary_status = _primary_observation_status(collection_queue, primary_tickers)
    staging_row = staging_summary.iloc[0].to_dict() if not staging_summary.empty else {}
    overall = _overall_status(
        replay_dates=replay_dates,
        staging_status=str(staging_row.get("staging_status", "NO_STAGING_DATA")),
        promotion_gate=str(staging_row.get("production_promotion_gate", "BLOCKED")),
        blocking_issue_count=int(staging_row.get("blocking_issue_count", 0) or 0),
    )

    source_summary = {
        "registry_available": Path(work_queue.source_registry_file).exists(),
        "verification_log_available": Path(work_queue.verification_log_file).exists(),
        "review_queue_rows": len(source_review),
        "blocked_sources": int((source_review.get("required_action", pd.Series()) == "BLOCK_SOURCE").sum())
        if not source_review.empty and "required_action" in source_review.columns
        else 0,
    }

    return {
        "generated_at": generated_at,
        "overall_status": overall,
        "production_file_exists": Path(work_queue.production_file).exists(),
        "staging_file_exists": Path(work_queue.staging_file).exists(),
        "source_registry_exists": Path(work_queue.source_registry_file).exists(),
        "verification_log_exists": Path(work_queue.verification_log_file).exists(),
        "universe_ticker_count": universe_ticker_count,
        "replay_date_count": len(replay_dates),
        "high_priority_collection_count": high_count,
        "medium_priority_collection_count": medium_count,
        "low_priority_collection_count": low_count,
        "primary_observation_tickers": list(primary_tickers),
        "primary_observation_source": primary_source,
        "primary_observation_collection_status": primary_status,
        "staging_validation_summary": staging_row,
        "source_review_summary": source_summary,
        "pit_gate_status": pit_status.get("pit_gate_status", "BLOCKED"),
        "survivorship_risk_status": pit_status.get("survivorship_risk_status", "NOT_CONTROLLED"),
        "paper_readiness_impact": "still_not_paper_ready",
        "recommended_manual_steps": _recommended_manual_steps(
            overall=overall,
            staging_status=str(staging_row.get("staging_status", "NO_STAGING_DATA")),
            primary_status=primary_status,
        ),
        "required_before_pit_watch": [
            "Verified production historical_membership.csv imported manually.",
            "Replay-date membership coverage >= 0.70 with non-synthetic sources.",
            "Source registry and verification log populated for referenced rows.",
        ],
        "required_before_pit_pass": [
            "Production historical_membership.csv with full required schema.",
            "Non-synthetic source and source_as_of_date populated for all rows.",
            "Replay-date and ticker coverage >= 0.95 with low invalid/overlap rate.",
        ],
        "do_not_do_next": DO_NOT_DO_NEXT,
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "Work queue lists collection tasks; it does not create membership data.",
            "Collection queue readiness is not paper-ready authorization.",
        ],
        "limitations": [
            "Queue rows describe evidence to collect; they are not verified membership records.",
            "PIT gate remains BLOCKED until validated production dataset is imported.",
            f"Primary observation source: {primary_source}.",
        ],
        "production_file_should_be_created": False,
        "curation_staging_status": curation_report.get("staging_status"),
    }


def update_historical_membership_work_queue(
    config: ScoringConfig,
    generated_at: str,
) -> dict[str, Path]:
    work_queue = config.historical_membership_work_queue
    if not work_queue.enabled:
        return {}

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "historical_membership_collection_queue": output_dir / work_queue.output_collection_queue_file,
        "historical_membership_source_review_queue": output_dir / work_queue.output_source_review_queue_file,
        "historical_membership_staging_validation_summary": output_dir / work_queue.output_staging_summary_file,
        "historical_membership_work_queue_report": output_dir / work_queue.output_report_file,
    }
    try:
        results = run_historical_membership_work_queue(
            config=config,
            work_queue=work_queue,
            generated_at=generated_at,
        )
        _write_csv(paths["historical_membership_collection_queue"], results["historical_membership_collection_queue"])
        _write_csv(paths["historical_membership_source_review_queue"], results["historical_membership_source_review_queue"])
        _write_csv(
            paths["historical_membership_staging_validation_summary"],
            results["historical_membership_staging_validation_summary"],
        )
        _write_json(paths["historical_membership_work_queue_report"], results["historical_membership_work_queue_report"])
    except Exception as exc:
        empty_report = {
            "generated_at": generated_at,
            "overall_status": "NO_REPLAY_DATES_AVAILABLE",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "pit_gate_status": "BLOCKED",
            "paper_readiness_impact": "still_not_paper_ready",
        }
        _write_json(paths["historical_membership_work_queue_report"], empty_report)
        _write_csv(paths["historical_membership_collection_queue"], pd.DataFrame(columns=COLLECTION_QUEUE_COLUMNS))
        _write_csv(paths["historical_membership_source_review_queue"], pd.DataFrame(columns=SOURCE_REVIEW_QUEUE_COLUMNS))
        _write_csv(paths["historical_membership_staging_validation_summary"], pd.DataFrame(columns=STAGING_SUMMARY_COLUMNS))
    return paths


def _load_replay_context(
    config: ScoringConfig,
    work_queue: HistoricalMembershipWorkQueueConfig,
) -> tuple[list[str], dict[str, int]]:
    replay_path = _resolve_scoring_path(config, work_queue.replay_scores_file)
    dates = compute_replay_dates(replay_path)
    if not dates or not replay_path.exists():
        return dates, {}
    try:
        frame = pd.read_csv(replay_path)
    except (OSError, pd.errors.ParserError, ValueError):
        return dates, {}
    ticker_counts: dict[str, int] = {}
    if not frame.empty and "ticker" in frame.columns:
        counts = frame["ticker"].astype(str).str.upper().value_counts()
        ticker_counts = {str(k): int(v) for k, v in counts.items()}
    return dates, ticker_counts


def _load_primary_observation_tickers(
    config: ScoringConfig,
    work_queue: HistoricalMembershipWorkQueueConfig,
) -> tuple[tuple[str, ...], str]:
    snapshot_path = _resolve_scoring_path(config, work_queue.manual_dry_run_snapshot_file)
    if snapshot_path.exists():
        try:
            snapshot = pd.read_csv(snapshot_path)
            if not snapshot.empty and "ticker" in snapshot.columns:
                tickers = tuple(
                    sorted({str(value).upper() for value in snapshot["ticker"].dropna().unique()})
                )
                primary = config.data_expansion_review.primary_observation_tickers
                filtered = tuple(ticker for ticker in primary if ticker in tickers) or tickers[:5]
                if filtered:
                    return filtered, "manual_dry_run_candidate_snapshot"
        except (OSError, pd.errors.ParserError, ValueError):
            pass
    fallback = config.data_expansion_review.primary_observation_tickers or DEFAULT_PRIMARY_OBSERVATION
    return fallback, "data_expansion_review.primary_observation_tickers"


def _collection_priority(
    *,
    ticker: str,
    primary_tickers: tuple[str, ...],
    replay_count: int,
    max_replay_count: int,
    membership_status: str,
) -> str:
    if membership_status == "OK":
        return "LOW"
    if ticker in primary_tickers:
        return "HIGH"
    if max_replay_count and replay_count >= max_replay_count * 0.5:
        return "HIGH"
    if replay_count > 0:
        return "MEDIUM"
    return "LOW"


def _collection_note(
    *,
    membership_status: str,
    primary_source: str,
    ticker: str,
    primary_tickers: tuple[str, ...],
) -> str:
    if membership_status == "OK":
        return "Membership coverage complete for replay window; verify source metadata separately."
    if ticker in primary_tickers:
        return f"Primary observation ticker from {primary_source}; collect verified membership interval."
    return "Collect verified membership interval covering replay window."


def _source_required_action(
    *,
    audit_status: str,
    verification_status: str,
    missing_fields: list[str],
    referenced_count: int,
) -> str:
    if audit_status == "BLOCKED" or verification_status == "REJECTED":
        return "BLOCK_SOURCE"
    if missing_fields:
        return "ADD_SOURCE_METADATA"
    if referenced_count == 0:
        return "LINK_STAGING_SOURCE"
    if verification_status in {"UNVERIFIED", ""}:
        return "VERIFY_SOURCE"
    if verification_status == "PARTIALLY_VERIFIED":
        return "COMPLETE_SOURCE_VERIFICATION"
    return "NO_ACTION_IF_ALREADY_VERIFIED"


def _staging_next_action(staging_status: str, curation_report: dict[str, object]) -> str:
    actions = curation_report.get("required_manual_actions")
    if isinstance(actions, list) and actions:
        return str(actions[0])
    if staging_status == "NO_STAGING_DATA":
        return "prepare verified staging file and source registry"
    if staging_status == "INVALID_SCHEMA":
        return "fix staging schema before re-validation"
    if staging_status == "NEEDS_SOURCE_VERIFICATION":
        return "complete source registry and verification log"
    if staging_status in {"READY_FOR_MANUAL_REVIEW", "READY_FOR_VALIDATED_IMPORT"}:
        return "perform manual review before production import"
    return "review staging validation summary"


def _primary_observation_status(
    collection_queue: pd.DataFrame,
    primary_tickers: tuple[str, ...],
) -> dict[str, str]:
    status: dict[str, str] = {}
    if collection_queue.empty:
        return {ticker: "UNKNOWN" for ticker in primary_tickers}
    for ticker in primary_tickers:
        rows = collection_queue[collection_queue["ticker"] == ticker]
        if rows.empty:
            status[ticker] = "NOT_IN_UNIVERSE"
        else:
            status[ticker] = str(rows.iloc[0]["current_membership_status"])
    return status


def _overall_status(
    *,
    replay_dates: list[str],
    staging_status: str,
    promotion_gate: str,
    blocking_issue_count: int,
) -> str:
    if not replay_dates:
        return "NO_REPLAY_DATES_AVAILABLE"
    if staging_status in {"READY_FOR_MANUAL_REVIEW", "READY_FOR_VALIDATED_IMPORT"}:
        return "STAGING_READY_FOR_REVIEW"
    if staging_status in {"INVALID_SCHEMA", "BLOCKED_BY_DATA_ISSUES"} or blocking_issue_count:
        if staging_status != "NO_STAGING_DATA":
            return "STAGING_BLOCKED_BY_ISSUES"
    if promotion_gate in {"READY_FOR_MANUAL_REVIEW", "READY_FOR_VALIDATED_IMPORT"}:
        return "STAGING_READY_FOR_REVIEW"
    return "COLLECTION_WORK_QUEUE_READY"


def _recommended_manual_steps(
    *,
    overall: str,
    staging_status: str,
    primary_status: dict[str, str],
) -> list[str]:
    steps = [
        "Use collection queue to gather verified membership intervals per ticker.",
        "Populate source registry and verification log before staging import review.",
    ]
    if staging_status == "NO_STAGING_DATA":
        steps.append("Prepare data/historical_membership.staging.csv from verified sources.")
    missing_primary = [ticker for ticker, status in primary_status.items() if status != "OK"]
    if missing_primary:
        steps.append(
            "Prioritize primary observation tickers: " + ", ".join(missing_primary) + "."
        )
    if overall == "STAGING_READY_FOR_REVIEW":
        steps.append("Perform manual review; do not auto-copy staging to production file.")
    return steps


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


def _resolve_scoring_path(config: ScoringConfig, path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    candidate = config.output_dir / path.name
    if candidate.exists():
        return candidate
    if path.exists():
        return path
    return config.output_dir / path.name


def _field_is_blank(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
