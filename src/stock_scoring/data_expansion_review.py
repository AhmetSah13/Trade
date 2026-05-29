from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import DataExpansionReviewConfig, ScoringConfig
from .pit_coverage_validation import run_pit_coverage_validation, sync_point_in_time_report
from .pit_membership import (
    build_data_readiness_gate_report,
)
from .sector_mapping import (
    baseline_sector_map_for_universe,
    coverage_stats,
    is_unknown_sector,
    load_sector_map,
    load_ticker_categories,
    load_universe_tickers,
    validate_no_duplicate_tickers,
)
from .score_return_validation import INTERPRETATION_GUARDRAILS, _sanitize_report

PIT_REQUIRED_FIELDS = (
    "ticker",
    "effective_from",
    "effective_to",
    "universe",
    "source",
    "source_as_of_date",
    "notes",
)

FORBIDDEN_ACTION_TERMS = frozenset(
    {
        "buy",
        "sell",
        "recommendation",
        "trade",
        "order",
        "execute",
        "edge confirmed",
        "profit guaranteed",
        "outperform expected",
    }
)


def _is_unknown_sector(sector: object) -> bool:
    return is_unknown_sector(sector)


def build_sector_mapping_quality_report(
    *,
    config: ScoringConfig,
    review_config: DataExpansionReviewConfig,
    universe_tickers: list[str],
    sector_map: dict[str, str],
    generated_at: str,
) -> dict[str, object]:
    after = coverage_stats(universe_tickers, sector_map)
    baseline_map = baseline_sector_map_for_universe(universe_tickers)
    before = coverage_stats(universe_tickers, baseline_map)

    primary_tickers = [str(ticker).upper() for ticker in review_config.primary_observation_tickers]
    primary_unknown = [
        ticker
        for ticker in primary_tickers
        if _is_unknown_sector(sector_map.get(ticker))
    ]
    primary_before_unknown = [
        ticker
        for ticker in primary_tickers
        if _is_unknown_sector(baseline_map.get(ticker))
    ]

    new_mappings = sorted(
        ticker
        for ticker in universe_tickers
        if not _is_unknown_sector(sector_map.get(ticker))
        and _is_unknown_sector(baseline_map.get(ticker))
    )

    return {
        "generated_at": generated_at,
        "universe": config.universe,
        "ticker_count": after["ticker_count"],
        "mapped_ticker_count": after["mapped_ticker_count"],
        "unknown_ticker_count": after["unknown_ticker_count"],
        "coverage_rate": after["coverage_rate"],
        "unknown_sector_share": after["unknown_sector_share"],
        "unknown_tickers": after["unknown_tickers"][:50],
        "sector_counts": after["sector_counts"],
        "primary_observation_tickers": primary_tickers,
        "primary_observation_unknown_count": len(primary_unknown),
        "primary_observation_unknown_tickers": primary_unknown,
        "coverage_before": before["coverage_rate"],
        "coverage_after": after["coverage_rate"],
        "mapping_changes_summary": {
            "newly_mapped_tickers": new_mappings[:50],
            "newly_mapped_count": len(new_mappings),
            "primary_unknown_before": primary_before_unknown,
            "primary_unknown_after": primary_unknown,
        },
        "remaining_mapping_gaps": after["unknown_tickers"][:50],
        "data_quality_impact": (
            "Primary observation sector diagnostics improved."
            if len(primary_unknown) < len(primary_before_unknown)
            else "Sector mapping gaps remain for observation and concentration diagnostics."
        ),
        "recommended_next_actions": _sector_mapping_actions(after["unknown_tickers"], float(after["coverage_rate"])),
    }


def build_sector_mapping_report(
    *,
    config: ScoringConfig,
    review_config: DataExpansionReviewConfig,
    universe_tickers: list[str],
    sector_map: dict[str, str],
    candidate_snapshot: pd.DataFrame,
    generated_at: str,
) -> dict[str, object]:
    mapped = [ticker for ticker in universe_tickers if not _is_unknown_sector(sector_map.get(ticker))]
    unknown = [ticker for ticker in universe_tickers if _is_unknown_sector(sector_map.get(ticker))]
    coverage = len(mapped) / len(universe_tickers) if universe_tickers else 0.0
    unknown_share = len(unknown) / len(universe_tickers) if universe_tickers else 0.0

    sector_counts: dict[str, int] = {}
    for ticker in universe_tickers:
        sector = sector_map.get(ticker, "unknown")
        sector_key = "unknown" if _is_unknown_sector(sector) else str(sector)
        sector_counts[sector_key] = sector_counts.get(sector_key, 0) + 1

    snapshot_unknown_count = 0
    snapshot_unknown_tickers: list[str] = []
    if not candidate_snapshot.empty and "sector_mapping_status" in candidate_snapshot.columns:
        focus = candidate_snapshot
        if "selected_for_observation" in candidate_snapshot.columns:
            focus = candidate_snapshot[candidate_snapshot["selected_for_observation"] == True]  # noqa: E712
        unknown_rows = focus[focus["sector_mapping_status"] == "UNKNOWN"]
        snapshot_unknown_count = int(unknown_rows["ticker"].nunique()) if not unknown_rows.empty else 0
        snapshot_unknown_tickers = sorted(
            {str(ticker) for ticker in unknown_rows["ticker"].dropna().unique()}
        )

    can_proceed = coverage >= 0.40 and snapshot_unknown_count <= review_config.max_unknown_in_primary_snapshot

    return {
        "generated_at": generated_at,
        "ticker_count": len(universe_tickers),
        "mapped_ticker_count": len(mapped),
        "unknown_ticker_count": len(unknown),
        "coverage_rate": round(coverage, 4),
        "unknown_sector_share": round(unknown_share, 4),
        "unknown_tickers": unknown[:50],
        "sector_counts": sector_counts,
        "candidate_snapshot_unknown_count": snapshot_unknown_count,
        "candidate_snapshot_unknown_tickers": snapshot_unknown_tickers,
        "recommended_mapping_actions": _sector_mapping_actions(unknown, coverage),
        "can_proceed_with_manual_dry_run": can_proceed,
        "limitations": [
            "Sector mapping uses local ticker_categories.csv only; no external provider fetch in this step.",
            "Unknown sector tickers reduce concentration and sector-governance interpretation quality.",
        ],
    }


def build_pit_data_requirements_report(
    *,
    config: ScoringConfig,
    inputs: dict[str, object],
    generated_at: str,
    membership_quality_report: dict[str, object] | None = None,
) -> dict[str, object]:
    pit_report = inputs.get("point_in_time_report")
    if not isinstance(pit_report, dict):
        pit_report = {}
    universe_snapshot = inputs.get("universe_snapshot")
    if not isinstance(universe_snapshot, dict):
        universe_snapshot = {}

    pit_mode = str(
        pit_report.get("point_in_time_mode", config.universe_tracking.point_in_time_mode)
    )
    survivorship = str(
        pit_report.get(
            "survivorship_risk_status",
            universe_snapshot.get("survivorship_risk_status", "NOT_CONTROLLED"),
        )
    )
    historical_available = bool(pit_report.get("historical_membership_available"))
    gate_status = "BLOCKED"

    blockers: list[str] = []
    if membership_quality_report:
        membership_status = str(membership_quality_report.get("historical_membership_status", "MISSING"))
        survivorship = str(membership_quality_report.get("survivorship_risk_status", survivorship))
        gate_status = str(membership_quality_report.get("pit_gate_status", gate_status))
        historical_available = membership_status == "VALID" and gate_status != "BLOCKED"
        if membership_status == "MISSING":
            blockers.append("HISTORICAL_MEMBERSHIP_MISSING")
        if membership_status == "INVALID_SCHEMA":
            blockers.append("INVALID_MEMBERSHIP_SCHEMA")
    elif not historical_available:
        blockers.append("HISTORICAL_MEMBERSHIP_MISSING")

    if pit_mode == "local_snapshot":
        blockers.append("LOCAL_SNAPSHOT_ONLY")
    if survivorship == "NOT_CONTROLLED":
        blockers.append("SURVIVORSHIP_NOT_CONTROLLED")
    if not membership_quality_report and historical_available and pit_mode != "local_snapshot":
        gate_status = "WATCH"

    return {
        "generated_at": generated_at,
        "current_point_in_time_status": str(
            pit_report.get("point_in_time_status", "LOCAL_SNAPSHOT_ONLY")
        ),
        "current_survivorship_risk_status": survivorship,
        "current_universe_mode": pit_mode,
        "historical_membership_available": historical_available,
        "required_historical_membership_schema": list(PIT_REQUIRED_FIELDS),
        "required_fields": list(PIT_REQUIRED_FIELDS),
        "recommended_data_sources_description": (
            "Historical index membership file with ticker effective dates per universe, "
            "maintained as a static research dataset with source_as_of_date metadata."
        ),
        "implementation_plan": [
            "Create historical_membership.csv using required schema.",
            "Set universe_tracking.historical_membership_file in stock_scoring.yaml.",
            "Switch universe_tracking.point_in_time_mode to historical_membership_file after validation.",
            "Document accepted survivorship risk if full PIT reconstruction remains unavailable.",
        ],
        "blockers": blockers,
        "gate_status": gate_status,
        "limitations": [
            "Full PIT reconstruction is not implemented in this review step.",
            "Local snapshot mode cannot eliminate survivorship bias without historical membership data.",
        ],
    }


def run_data_expansion_review(
    *,
    config: ScoringConfig,
    review_config: DataExpansionReviewConfig,
    inputs: dict[str, object],
    candidate_snapshot: pd.DataFrame,
    generated_at: str | None,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    universe_file = Path(review_config.universe_file)
    universe_tickers = load_universe_tickers(config.ticker_file or universe_file)
    categories_file = Path(review_config.ticker_categories_file)
    if not categories_file.is_absolute() and config.ticker_categories_file:
        categories_file = config.ticker_categories_file
    sector_map = load_sector_map(categories_file)

    sector_report = build_sector_mapping_report(
        config=config,
        review_config=review_config,
        universe_tickers=universe_tickers,
        sector_map=sector_map,
        candidate_snapshot=candidate_snapshot,
        generated_at=generated,
    )
    sector_quality = build_sector_mapping_quality_report(
        config=config,
        review_config=review_config,
        universe_tickers=universe_tickers,
        sector_map=sector_map,
        generated_at=generated,
    )
    pit_validation = run_pit_coverage_validation(
        config=config,
        review_config=review_config,
        generated_at=generated,
    )
    membership_quality = pit_validation["historical_membership_quality_report"]
    gap_report = pit_validation["pit_membership_gap_report"]
    pit_readiness = pit_validation["pit_readiness_report"]
    data_readiness = build_data_readiness_gate_report(
        generated_at=generated,
        sector_quality_report=sector_quality,
        membership_quality_report=membership_quality,
        pit_readiness_report=pit_readiness if isinstance(pit_readiness, dict) else {},
        inputs=inputs,
    )
    pit_report = build_pit_data_requirements_report(
        config=config,
        inputs=inputs,
        generated_at=generated,
        membership_quality_report=membership_quality,
    )
    return {
        "sector_mapping_expansion_report": sector_report,
        "sector_mapping_quality_report": sector_quality,
        "pit_data_requirements_report": pit_report,
        "historical_membership_quality_report": membership_quality,
        "pit_membership_gap_report": gap_report,
        "data_readiness_gate_report": data_readiness,
        "pit_coverage_by_replay_date": pit_validation["pit_coverage_by_replay_date"],
        "pit_ticker_membership_coverage": pit_validation["pit_ticker_membership_coverage"],
        "pit_membership_validation_issues": pit_validation["pit_membership_validation_issues"],
        "pit_readiness_report": pit_readiness,
    }


def update_data_expansion_review(
    config: ScoringConfig,
    generated_at: str,
    candidate_snapshot: pd.DataFrame | None = None,
) -> dict[str, Path]:
    review = config.data_expansion_review
    if not review.enabled:
        return {}

    output_dir = config.output_dir
    paths = _review_output_paths(output_dir, review)

    try:
        inputs = _load_review_inputs(output_dir)
        snapshot = candidate_snapshot if candidate_snapshot is not None else pd.DataFrame()
        results = run_data_expansion_review(
            config=config,
            review_config=review,
            inputs=inputs,
            candidate_snapshot=snapshot,
            generated_at=generated_at,
        )
        return write_data_expansion_results(paths, results, config.output_dir)
    except Exception as exc:
        empty_sector = {
            "generated_at": generated_at,
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
        empty_pit = {
            "generated_at": generated_at,
            "status": "ERROR",
            "gate_status": "BLOCKED",
            "error_message": str(exc),
        }
        write_sector_mapping_report(paths["sector_mapping_expansion_report"], empty_sector)
        write_pit_requirements_report(paths["pit_data_requirements_report"], empty_pit)
        return {
            "sector_mapping_expansion_report": paths["sector_mapping_expansion_report"],
            "pit_data_requirements_report": paths["pit_data_requirements_report"],
        }


def _review_output_paths(output_dir: Path, review: DataExpansionReviewConfig) -> dict[str, Path]:
    return {
        "sector_mapping_expansion_report": output_dir / review.output_sector_mapping_report_file,
        "sector_mapping_quality_report": output_dir / review.output_sector_quality_report_file,
        "pit_data_requirements_report": output_dir / review.output_pit_requirements_report_file,
        "historical_membership_quality_report": output_dir / review.output_historical_membership_quality_report_file,
        "pit_membership_gap_report": output_dir / review.output_pit_membership_gap_report_file,
        "data_readiness_gate_report": output_dir / review.output_data_readiness_gate_report_file,
        "pit_coverage_by_replay_date": output_dir / review.output_pit_coverage_by_replay_date_file,
        "pit_ticker_membership_coverage": output_dir / review.output_pit_ticker_membership_coverage_file,
        "pit_membership_validation_issues": output_dir / review.output_pit_membership_validation_issues_file,
        "pit_readiness_report": output_dir / review.output_pit_readiness_report_file,
    }


def write_data_expansion_results(
    paths: dict[str, Path],
    results: dict[str, object],
    output_dir: Path | None = None,
) -> dict[str, Path]:
    write_sector_mapping_report(
        paths["sector_mapping_expansion_report"],
        results["sector_mapping_expansion_report"],
    )
    write_sector_mapping_report(
        paths["sector_mapping_quality_report"],
        results["sector_mapping_quality_report"],
    )
    write_pit_requirements_report(
        paths["pit_data_requirements_report"],
        results["pit_data_requirements_report"],
    )
    write_pit_requirements_report(
        paths["historical_membership_quality_report"],
        results["historical_membership_quality_report"],
    )
    write_pit_membership_gap_report(
        paths["pit_membership_gap_report"],
        results["pit_membership_gap_report"],
    )
    write_pit_membership_gap_report(
        paths["pit_coverage_by_replay_date"],
        results["pit_coverage_by_replay_date"],
    )
    write_pit_membership_gap_report(
        paths["pit_ticker_membership_coverage"],
        results["pit_ticker_membership_coverage"],
    )
    write_pit_membership_gap_report(
        paths["pit_membership_validation_issues"],
        results["pit_membership_validation_issues"],
    )
    write_pit_requirements_report(
        paths["data_readiness_gate_report"],
        results["data_readiness_gate_report"],
    )
    write_pit_requirements_report(
        paths["pit_readiness_report"],
        results["pit_readiness_report"],
    )
    if output_dir is not None and isinstance(results.get("pit_readiness_report"), dict):
        sync_point_in_time_report(output_dir, results["pit_readiness_report"])
    return paths


def write_sector_mapping_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
    return path


def write_pit_requirements_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
    return path


def write_pit_membership_gap_report(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _sector_mapping_actions(unknown: list[str], coverage: float) -> list[str]:
    actions: list[str] = []
    if coverage < 0.60:
        actions.append("Expand ticker_categories.csv for universe tickers missing sector/category mapping.")
    if unknown:
        actions.append(
            f"Review unknown tickers manually before relying on sector concentration diagnostics ({len(unknown)} tickers)."
        )
    actions.append("Keep uncertain mappings as unknown rather than guessing sector labels.")
    if not actions:
        actions.append("Maintain current mapping file; periodic manual review recommended.")
    return actions


def _load_review_inputs(output_dir: Path) -> dict[str, object]:
    loaded: dict[str, object] = {}
    for name, key in (
        ("point_in_time_report.json", "point_in_time_report"),
        ("universe_snapshot.json", "universe_snapshot"),
    ):
        path = output_dir / name
        if path.exists():
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))
        else:
            loaded[key] = {}
    return loaded


def _sanitize_report_extended(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _sanitize_report_extended(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_report_extended(item) for item in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return _sanitize_report(value)


def contains_forbidden_action_language(text: str) -> bool:
    lowered = text.lower()
    for term in FORBIDDEN_ACTION_TERMS:
        if " " in term:
            if term in lowered:
                return True
        elif re.search(rf"\b{re.escape(term)}\b", lowered):
            return True
    return False


def interpretation_guardrails() -> list[str]:
    return list(INTERPRETATION_GUARDRAILS) + [
        "Data expansion review is planning evidence only; not deployment authorization.",
    ]
