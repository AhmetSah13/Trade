from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import DataExpansionReviewConfig, ScoringConfig
from .ranking_robustness import load_sector_map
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
    if sector is None:
        return True
    normalized = str(sector).strip().lower()
    return normalized in {"", "unknown", "nan", "none"}


def load_universe_tickers(universe_file: Path) -> list[str]:
    if not universe_file.exists():
        return []
    return [
        line.strip().upper()
        for line in universe_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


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
) -> dict[str, object]:
    pit_report = inputs.get("point_in_time_report")
    if not isinstance(pit_report, dict):
        pit_report = {}
    universe_snapshot = inputs.get("universe_snapshot")
    if not isinstance(universe_snapshot, dict):
        universe_snapshot = {}

    historical_available = bool(
        pit_report.get("historical_membership_available")
        or config.universe_tracking.historical_membership_file
    )
    pit_mode = str(
        pit_report.get("point_in_time_mode", config.universe_tracking.point_in_time_mode)
    )
    survivorship = str(
        pit_report.get("survivorship_risk_status", universe_snapshot.get("survivorship_risk_status", "NOT_CONTROLLED"))
    )

    blockers: list[str] = []
    if not historical_available:
        blockers.append("HISTORICAL_MEMBERSHIP_MISSING")
    if pit_mode == "local_snapshot":
        blockers.append("LOCAL_SNAPSHOT_ONLY")
    if survivorship == "NOT_CONTROLLED":
        blockers.append("SURVIVORSHIP_NOT_CONTROLLED")

    gate_status = "BLOCKED"
    if historical_available and pit_mode != "local_snapshot":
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
    pit_report = build_pit_data_requirements_report(
        config=config,
        inputs=inputs,
        generated_at=generated,
    )
    return {
        "sector_mapping_expansion_report": sector_report,
        "pit_data_requirements_report": pit_report,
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
    sector_path = output_dir / review.output_sector_mapping_report_file
    pit_path = output_dir / review.output_pit_requirements_report_file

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
        write_sector_mapping_report(sector_path, results["sector_mapping_expansion_report"])
        write_pit_requirements_report(pit_path, results["pit_data_requirements_report"])
        return {
            "sector_mapping_expansion_report": sector_path,
            "pit_data_requirements_report": pit_path,
        }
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
        write_sector_mapping_report(sector_path, empty_sector)
        write_pit_requirements_report(pit_path, empty_pit)
        return {
            "sector_mapping_expansion_report": sector_path,
            "pit_data_requirements_report": pit_path,
        }


def write_sector_mapping_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
    return path


def write_pit_requirements_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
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
