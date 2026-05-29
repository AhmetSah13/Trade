from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import DataExpansionReviewConfig, ScoringConfig
from .pit_membership import (
    GAP_COLUMNS,
    MEMBERSHIP_STATUS_INVALID_SCHEMA,
    MEMBERSHIP_STATUS_MISSING,
    MEMBERSHIP_STATUS_VALID,
    PIT_REQUIRED_FIELDS,
    SYNTHETIC_SOURCE_MARKERS,
    build_pit_membership_gap_report,
    compute_replay_dates,
    count_invalid_rows,
    count_overlapping_membership_rows,
    load_historical_membership_file,
    membership_is_synthetic,
    ticker_active_on_date,
)
from .score_return_validation import INTERPRETATION_GUARDRAILS
from .sector_mapping import load_universe_tickers

REPLAY_COVERAGE_COLUMNS = [
    "generated_at",
    "replay_date",
    "universe",
    "expected_ticker_count",
    "covered_ticker_count",
    "missing_ticker_count",
    "coverage_rate",
    "missing_tickers",
    "pit_coverage_status",
    "diagnostic_note",
]

TICKER_COVERAGE_COLUMNS = [
    "generated_at",
    "ticker",
    "universe",
    "has_membership_record",
    "first_effective_from",
    "last_effective_to",
    "covered_replay_dates",
    "missing_replay_dates",
    "coverage_rate",
    "source_count",
    "source_status",
    "membership_status",
    "diagnostic_note",
]

ISSUE_COLUMNS = [
    "generated_at",
    "ticker",
    "universe",
    "issue_type",
    "severity",
    "affected_rows",
    "affected_dates",
    "diagnostic_note",
]

DO_NOT_DO_NEXT = [
    "Do not treat PIT coverage validation as paper-ready or live-ready authorization.",
    "Do not enable broker integration from membership coverage outputs alone.",
    "Do not switch production scoring based on partial PIT coverage.",
    "Do not use synthetic fixture membership as production survivorship control.",
]


@dataclass(frozen=True)
class PitValidationContext:
    generated_at: str
    membership_path: Path
    membership_status: str
    messages: tuple[str, ...]
    missing_fields: tuple[str, ...]
    frame: pd.DataFrame
    universe_name: str
    universe_tickers: tuple[str, ...]
    replay_dates: tuple[str, ...]
    synthetic: bool
    production_dataset_available: bool
    invalid_rows: int
    overlaps: int
    source_completeness_rate: float
    ticker_coverage_rate: float
    replay_date_coverage_rate: float


def run_pit_coverage_validation(
    *,
    config: ScoringConfig,
    review_config: DataExpansionReviewConfig,
    generated_at: str,
    replay_dates: list[str] | None = None,
) -> dict[str, object]:
    ctx = build_pit_validation_context(
        config=config,
        review_config=review_config,
        generated_at=generated_at,
        replay_dates=replay_dates,
    )
    replay_df = build_pit_coverage_by_replay_date(ctx)
    ticker_df = build_pit_ticker_membership_coverage(ctx)
    issues_df = build_pit_membership_validation_issues(ctx)
    readiness = build_pit_readiness_report(ctx, issues_df)
    membership_quality = build_enriched_membership_quality_report(ctx, readiness)
    gap_report = build_pit_membership_gap_report(
        config=config,
        review_config=review_config,
        generated_at=generated_at,
        replay_dates=list(ctx.replay_dates),
    )
    return {
        "pit_coverage_by_replay_date": replay_df,
        "pit_ticker_membership_coverage": ticker_df,
        "pit_membership_validation_issues": issues_df,
        "pit_readiness_report": readiness,
        "historical_membership_quality_report": membership_quality,
        "pit_membership_gap_report": gap_report,
    }


def build_pit_validation_context(
    *,
    config: ScoringConfig,
    review_config: DataExpansionReviewConfig,
    generated_at: str,
    replay_dates: list[str] | None,
) -> PitValidationContext:
    membership_path = Path(review_config.historical_membership_file or "")
    frame, status, messages = load_historical_membership_file(membership_path)
    missing_fields = tuple(
        field for field in PIT_REQUIRED_FIELDS if frame.empty or field not in frame.columns
    )
    if replay_dates is None:
        replay_dates = compute_replay_dates(config.output_dir / "historical_replay_scores.csv")
    universe_tickers = tuple(
        load_universe_tickers(config.ticker_file or Path(review_config.universe_file))
    )
    synthetic = membership_is_synthetic(frame) if status == MEMBERSHIP_STATUS_VALID else False
    production_dataset_available = (
        status == MEMBERSHIP_STATUS_VALID and membership_path.exists() and not synthetic
    )
    invalid_rows = count_invalid_rows(frame) if status == MEMBERSHIP_STATUS_VALID else 0
    overlaps = count_overlapping_membership_rows(frame) if status == MEMBERSHIP_STATUS_VALID else 0
    source_completeness = _source_completeness_rate(frame, status)
    ticker_coverage, replay_coverage = _coverage_rates(
        frame=frame,
        status=status,
        universe_name=config.universe,
        universe_tickers=universe_tickers,
        replay_dates=tuple(replay_dates),
    )
    return PitValidationContext(
        generated_at=generated_at,
        membership_path=membership_path,
        membership_status=status,
        messages=tuple(messages),
        missing_fields=missing_fields,
        frame=frame,
        universe_name=config.universe,
        universe_tickers=universe_tickers,
        replay_dates=tuple(replay_dates),
        synthetic=synthetic,
        production_dataset_available=production_dataset_available,
        invalid_rows=invalid_rows,
        overlaps=overlaps,
        source_completeness_rate=source_completeness,
        ticker_coverage_rate=ticker_coverage,
        replay_date_coverage_rate=replay_coverage,
    )


def build_pit_coverage_by_replay_date(ctx: PitValidationContext) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if ctx.membership_status != MEMBERSHIP_STATUS_VALID or not ctx.replay_dates:
        status = "NOT_AVAILABLE" if ctx.membership_status != MEMBERSHIP_STATUS_VALID else "NOT_AVAILABLE"
        note = (
            f"Historical membership status={ctx.membership_status}."
            if ctx.membership_status != MEMBERSHIP_STATUS_VALID
            else "No replay dates available for coverage validation."
        )
        rows.append(
            _replay_row(
                ctx,
                replay_date="",
                expected=len(ctx.universe_tickers),
                covered=0,
                missing_tickers=list(ctx.universe_tickers),
                pit_status=status,
                note=note,
            )
        )
        return pd.DataFrame(rows, columns=REPLAY_COVERAGE_COLUMNS)

    universe_rows = _universe_rows(ctx)
    for replay_date in ctx.replay_dates:
        missing = [
            ticker
            for ticker in ctx.universe_tickers
            if not ticker_active_on_date(universe_rows, ticker, ctx.universe_name, pd.Timestamp(replay_date))
        ]
        covered = len(ctx.universe_tickers) - len(missing)
        rate = covered / len(ctx.universe_tickers) if ctx.universe_tickers else 0.0
        pit_status = _replay_pit_status(rate)
        rows.append(
            _replay_row(
                ctx,
                replay_date=replay_date,
                expected=len(ctx.universe_tickers),
                covered=covered,
                missing_tickers=missing,
                pit_status=pit_status,
                note="Replay-date membership coverage computed from effective date ranges.",
            )
        )
    return pd.DataFrame(rows, columns=REPLAY_COVERAGE_COLUMNS)


def build_pit_ticker_membership_coverage(ctx: PitValidationContext) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if ctx.membership_status != MEMBERSHIP_STATUS_VALID:
        for ticker in ctx.universe_tickers:
            rows.append(
                {
                    "generated_at": ctx.generated_at,
                    "ticker": ticker,
                    "universe": ctx.universe_name,
                    "has_membership_record": False,
                    "first_effective_from": "",
                    "last_effective_to": "",
                    "covered_replay_dates": 0,
                    "missing_replay_dates": len(ctx.replay_dates),
                    "coverage_rate": 0.0,
                    "source_count": 0,
                    "source_status": "MISSING",
                    "membership_status": "MISSING",
                    "diagnostic_note": f"Historical membership status={ctx.membership_status}.",
                }
            )
        return pd.DataFrame(rows, columns=TICKER_COVERAGE_COLUMNS)

    universe_rows = _universe_rows(ctx)
    for ticker in ctx.universe_tickers:
        ticker_rows = universe_rows[universe_rows["ticker"] == ticker]
        if ticker_rows.empty:
            rows.append(
                {
                    "generated_at": ctx.generated_at,
                    "ticker": ticker,
                    "universe": ctx.universe_name,
                    "has_membership_record": False,
                    "first_effective_from": "",
                    "last_effective_to": "",
                    "covered_replay_dates": 0,
                    "missing_replay_dates": len(ctx.replay_dates),
                    "coverage_rate": 0.0,
                    "source_count": 0,
                    "source_status": "MISSING",
                    "membership_status": "MISSING",
                    "diagnostic_note": "Ticker absent from historical membership file.",
                }
            )
            continue

        covered_dates = [
            date_str
            for date_str in ctx.replay_dates
            if ticker_active_on_date(universe_rows, ticker, ctx.universe_name, pd.Timestamp(date_str))
        ]
        missing_dates = [date_str for date_str in ctx.replay_dates if date_str not in covered_dates]
        rate = len(covered_dates) / len(ctx.replay_dates) if ctx.replay_dates else 0.0
        sources = {
            str(value).strip()
            for value in ticker_rows.get("source", pd.Series(dtype=str)).dropna()
            if str(value).strip()
        }
        source_status = "OK" if sources and not _sources_are_synthetic(sources) else "MISSING"
        membership_status = _ticker_membership_status(
            ticker_rows=ticker_rows,
            replay_coverage_rate=rate,
            sources=sources,
        )
        rows.append(
            {
                "generated_at": ctx.generated_at,
                "ticker": ticker,
                "universe": ctx.universe_name,
                "has_membership_record": True,
                "first_effective_from": _format_ts(ticker_rows["effective_from"].min()),
                "last_effective_to": _format_ts(ticker_rows["effective_to"].max()),
                "covered_replay_dates": len(covered_dates),
                "missing_replay_dates": len(missing_dates),
                "coverage_rate": round(rate, 4),
                "source_count": len(sources),
                "source_status": source_status,
                "membership_status": membership_status,
                "diagnostic_note": _ticker_diagnostic(membership_status, missing_dates),
            }
        )
    return pd.DataFrame(rows, columns=TICKER_COVERAGE_COLUMNS)


def build_pit_membership_validation_issues(ctx: PitValidationContext) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if ctx.membership_status == MEMBERSHIP_STATUS_MISSING:
        rows.append(
            _issue_row(
                ctx,
                ticker="",
                issue_type="MISSING_TICKER_MEMBERSHIP",
                severity="HIGH",
                affected_rows=0,
                affected_dates=len(ctx.replay_dates),
                note="Production historical membership file is missing.",
            )
        )
        return pd.DataFrame(rows, columns=ISSUE_COLUMNS)

    if ctx.membership_status == MEMBERSHIP_STATUS_INVALID_SCHEMA:
        for field in ctx.missing_fields:
            rows.append(
                _issue_row(
                    ctx,
                    ticker="",
                    issue_type="MISSING_REQUIRED_FIELD",
                    severity="HIGH",
                    affected_rows=0,
                    affected_dates=0,
                    note=f"Required field missing from schema: {field}.",
                )
            )
        return pd.DataFrame(rows, columns=ISSUE_COLUMNS)

    universe_rows = _universe_rows(ctx)
    if ctx.synthetic:
        rows.append(
            _issue_row(
                ctx,
                ticker="",
                issue_type="SYNTHETIC_SOURCE_NOT_PRODUCTION_READY",
                severity="HIGH",
                affected_rows=int(len(universe_rows)),
                affected_dates=len(ctx.replay_dates),
                note="Synthetic/test source detected; production PIT gate remains blocked.",
            )
        )

    for ticker in ctx.universe_tickers:
        ticker_rows = universe_rows[universe_rows["ticker"] == ticker]
        if ticker_rows.empty:
            rows.append(
                _issue_row(
                    ctx,
                    ticker=ticker,
                    issue_type="MISSING_TICKER_MEMBERSHIP",
                    severity="HIGH",
                    affected_rows=0,
                    affected_dates=len(ctx.replay_dates),
                    note="Ticker has no membership rows.",
                )
            )
            continue

        for _, row in ticker_rows.iterrows():
            if pd.isna(row.get("effective_from")) or pd.isna(row.get("effective_to")):
                rows.append(
                    _issue_row(
                        ctx,
                        ticker=ticker,
                        issue_type="INVALID_DATE_RANGE",
                        severity="HIGH",
                        affected_rows=1,
                        affected_dates=0,
                        note="effective_from/effective_to missing or invalid.",
                    )
                )
            elif row["effective_from"] > row["effective_to"]:
                rows.append(
                    _issue_row(
                        ctx,
                        ticker=ticker,
                        issue_type="INVALID_DATE_RANGE",
                        severity="HIGH",
                        affected_rows=1,
                        affected_dates=0,
                        note="effective_from is after effective_to.",
                    )
                )
            if _field_is_blank(row.get("source")):
                rows.append(
                    _issue_row(
                        ctx,
                        ticker=ticker,
                        issue_type="MISSING_SOURCE",
                        severity="MEDIUM",
                        affected_rows=1,
                        affected_dates=0,
                        note="Membership source metadata missing.",
                    )
                )
            if _field_is_blank(row.get("source_as_of_date")):
                rows.append(
                    _issue_row(
                        ctx,
                        ticker=ticker,
                        issue_type="MISSING_SOURCE_AS_OF_DATE",
                        severity="MEDIUM",
                        affected_rows=1,
                        affected_dates=0,
                        note="source_as_of_date metadata missing.",
                    )
                )

        missing_dates = [
            date_str
            for date_str in ctx.replay_dates
            if not ticker_active_on_date(universe_rows, ticker, ctx.universe_name, pd.Timestamp(date_str))
        ]
        if missing_dates:
            rows.append(
                _issue_row(
                    ctx,
                    ticker=ticker,
                    issue_type="REPLAY_DATE_NOT_COVERED",
                    severity="MEDIUM",
                    affected_rows=int(len(ticker_rows)),
                    affected_dates=len(missing_dates),
                    note="Membership effective ranges do not cover all replay dates.",
                )
            )

        overlap_count = count_overlapping_membership_rows(ticker_rows)
        if overlap_count:
            rows.append(
                _issue_row(
                    ctx,
                    ticker=ticker,
                    issue_type="OVERLAPPING_EFFECTIVE_RANGE",
                    severity="MEDIUM",
                    affected_rows=overlap_count,
                    affected_dates=0,
                    note="Overlapping effective membership ranges detected.",
                )
            )

    if not rows:
        rows.append(
            _issue_row(
                ctx,
                ticker="",
                issue_type="MISSING_TICKER_MEMBERSHIP",
                severity="LOW",
                affected_rows=0,
                affected_dates=0,
                note="No validation issues detected.",
            )
        )
    return pd.DataFrame(rows, columns=ISSUE_COLUMNS)


def build_pit_readiness_report(
    ctx: PitValidationContext,
    issues_df: pd.DataFrame,
) -> dict[str, object]:
    high_severity = int((issues_df["severity"] == "HIGH").sum()) if not issues_df.empty else 0
    invalid_issue_count = len(issues_df)
    pit_gate = _resolve_pit_gate_status(ctx, high_severity)
    survivorship = _resolve_survivorship_status(ctx, pit_gate)
    verdict = _readiness_verdict(ctx, pit_gate)
    blockers = _readiness_blockers(ctx, pit_gate)
    warnings = _readiness_warnings(ctx)

    return {
        "generated_at": ctx.generated_at,
        "historical_membership_file": str(ctx.membership_path),
        "historical_membership_status": ctx.membership_status,
        "pit_gate_status": pit_gate,
        "survivorship_risk_status": survivorship,
        "universe": ctx.universe_name,
        "universe_ticker_count": len(ctx.universe_tickers),
        "replay_date_count": len(ctx.replay_dates),
        "ticker_coverage_rate": round(ctx.ticker_coverage_rate, 4),
        "replay_date_coverage_rate": round(ctx.replay_date_coverage_rate, 4),
        "source_completeness_rate": round(ctx.source_completeness_rate, 4),
        "invalid_issue_count": invalid_issue_count,
        "high_severity_issue_count": high_severity,
        "synthetic_source_detected": ctx.synthetic,
        "production_dataset_available": ctx.production_dataset_available,
        "readiness_verdict": verdict,
        "paper_readiness_impact": "still_not_paper_ready",
        "blockers": blockers,
        "warnings": warnings,
        "pass_conditions": [
            "Production historical_membership.csv present with full required schema.",
            "Non-synthetic source and source_as_of_date populated for all rows.",
            "Replay-date coverage >= 0.95 and universe ticker coverage >= 0.95.",
            "Invalid and overlapping membership row rate remains near zero.",
        ],
        "recommended_next_big_step": _recommended_next_step(ctx, verdict),
        "do_not_do_next": DO_NOT_DO_NEXT,
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "PIT coverage validation is data-quality evidence only; not paper-ready authorization.",
            "PIT gate WATCH or PASS does not enable live or broker integration.",
        ],
        "limitations": list(ctx.messages)
        + [
            "This step validates membership schema and replay-date coverage; it is not full PIT reconstruction.",
            "Synthetic fixture membership cannot unlock production survivorship control.",
        ],
    }


def build_enriched_membership_quality_report(
    ctx: PitValidationContext,
    readiness: dict[str, object],
) -> dict[str, object]:
    if ctx.membership_status == MEMBERSHIP_STATUS_VALID:
        universe_rows = _universe_rows(ctx)
        earliest_from = universe_rows["effective_from"].min() if not universe_rows.empty else None
        latest_to = universe_rows["effective_to"].max() if not universe_rows.empty else None
        missing_membership_tickers = sorted(
            ticker
            for ticker in ctx.universe_tickers
            if ticker not in set(universe_rows["ticker"].astype(str).str.upper())
        )
    else:
        earliest_from = None
        latest_to = None
        missing_membership_tickers = list(ctx.universe_tickers)
    return {
        "generated_at": ctx.generated_at,
        "historical_membership_file": str(ctx.membership_path),
        "historical_membership_status": ctx.membership_status,
        "schema_valid": ctx.membership_status == MEMBERSHIP_STATUS_VALID,
        "required_fields": list(PIT_REQUIRED_FIELDS),
        "missing_fields": list(ctx.missing_fields),
        "row_count": int(len(ctx.frame)),
        "ticker_coverage_rate": readiness["ticker_coverage_rate"],
        "replay_date_coverage_rate": readiness["replay_date_coverage_rate"],
        "universe_coverage_rate": readiness["ticker_coverage_rate"],
        "source_completeness_rate": readiness["source_completeness_rate"],
        "earliest_effective_from": _format_ts(earliest_from),
        "latest_effective_to": _format_ts(latest_to),
        "invalid_rows_count": ctx.invalid_rows,
        "overlapping_membership_rows_count": ctx.overlaps,
        "missing_membership_tickers": missing_membership_tickers[:50],
        "pit_gate_status": readiness["pit_gate_status"],
        "survivorship_risk_status": readiness["survivorship_risk_status"],
        "readiness_verdict": readiness["readiness_verdict"],
        "production_dataset_available": readiness["production_dataset_available"],
        "synthetic_source_detected": readiness["synthetic_source_detected"],
        "limitations": readiness["limitations"],
        "recommended_next_actions": [readiness["recommended_next_big_step"]],
    }


def sync_point_in_time_report(output_dir: Path, readiness: dict[str, object]) -> None:
    path = output_dir / "point_in_time_report.json"
    if not path.exists():
        return
    try:
        import json

        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    report["pit_membership_gate_status"] = readiness.get("pit_gate_status")
    report["pit_readiness_verdict"] = readiness.get("readiness_verdict")
    report["survivorship_risk_status"] = readiness.get("survivorship_risk_status")
    report["historical_membership_status"] = readiness.get("historical_membership_status")
    report["production_dataset_available"] = readiness.get("production_dataset_available")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _coverage_rates(
    *,
    frame: pd.DataFrame,
    status: str,
    universe_name: str,
    universe_tickers: tuple[str, ...],
    replay_dates: tuple[str, ...],
) -> tuple[float, float]:
    if status != MEMBERSHIP_STATUS_VALID or not universe_tickers:
        return 0.0, 0.0
    universe_rows = frame[frame["universe"] == universe_name]
    if universe_rows.empty:
        universe_rows = frame
    membership_tickers = set(universe_rows["ticker"].astype(str).str.upper())
    missing = [ticker for ticker in universe_tickers if ticker not in membership_tickers]
    ticker_coverage = (len(universe_tickers) - len(missing)) / len(universe_tickers)
    if not replay_dates:
        return ticker_coverage, 0.0
    date_rates: list[float] = []
    for replay_date in replay_dates:
        covered = sum(
            1
            for ticker in universe_tickers
            if ticker_active_on_date(universe_rows, ticker, universe_name, pd.Timestamp(replay_date))
        )
        date_rates.append(covered / len(universe_tickers))
    replay_coverage = sum(date_rates) / len(date_rates)
    return ticker_coverage, replay_coverage


def _source_completeness_rate(frame: pd.DataFrame, status: str) -> float:
    if status != MEMBERSHIP_STATUS_VALID or frame.empty:
        return 0.0
    complete = 0
    for _, row in frame.iterrows():
        if not _field_is_blank(row.get("source")) and not _field_is_blank(row.get("source_as_of_date")):
            complete += 1
    return complete / len(frame)


def _resolve_pit_gate_status(ctx: PitValidationContext, high_severity_issues: int) -> str:
    if ctx.membership_status in {MEMBERSHIP_STATUS_MISSING, MEMBERSHIP_STATUS_INVALID_SCHEMA}:
        return "BLOCKED"
    if ctx.synthetic or not ctx.production_dataset_available:
        return "BLOCKED"
    if ctx.invalid_rows or ctx.overlaps or high_severity_issues:
        return "BLOCKED"
    if (
        ctx.source_completeness_rate >= 1.0
        and ctx.ticker_coverage_rate >= 0.95
        and ctx.replay_date_coverage_rate >= 0.95
    ):
        return "PASS"
    if ctx.ticker_coverage_rate >= 0.70 and ctx.replay_date_coverage_rate >= 0.70:
        return "WATCH"
    return "BLOCKED"


def _resolve_survivorship_status(ctx: PitValidationContext, pit_gate: str) -> str:
    if ctx.membership_status != MEMBERSHIP_STATUS_VALID or ctx.synthetic:
        return "NOT_CONTROLLED"
    if pit_gate == "PASS":
        return "CONTROLLED_BY_HISTORICAL_MEMBERSHIP"
    if pit_gate == "WATCH":
        return "PARTIALLY_CONTROLLED"
    return "NOT_CONTROLLED"


def _readiness_verdict(ctx: PitValidationContext, pit_gate: str) -> str:
    if ctx.membership_status == MEMBERSHIP_STATUS_MISSING:
        return "PIT_DATASET_MISSING"
    if ctx.membership_status == MEMBERSHIP_STATUS_INVALID_SCHEMA:
        return "PIT_DATASET_INVALID"
    if ctx.synthetic:
        return "PIT_DATASET_SYNTHETIC_ONLY"
    if pit_gate == "PASS":
        return "PIT_DATASET_READY_FOR_VALIDATION"
    if pit_gate == "WATCH":
        return "PIT_DATASET_PARTIAL_WATCH"
    return "PIT_DATASET_PARTIAL_WATCH"


def _readiness_blockers(ctx: PitValidationContext, pit_gate: str) -> list[str]:
    blockers: list[str] = []
    if ctx.membership_status == MEMBERSHIP_STATUS_MISSING:
        blockers.append("HISTORICAL_MEMBERSHIP_FILE_MISSING")
    if ctx.membership_status == MEMBERSHIP_STATUS_INVALID_SCHEMA:
        blockers.append("HISTORICAL_MEMBERSHIP_INVALID_SCHEMA")
    if ctx.synthetic:
        blockers.append("SYNTHETIC_SOURCE_NOT_PRODUCTION_READY")
    if pit_gate == "BLOCKED":
        blockers.append("PIT_MEMBERSHIP_GATE_BLOCKED")
    return blockers


def _readiness_warnings(ctx: PitValidationContext) -> list[str]:
    warnings: list[str] = []
    if ctx.overlaps:
        warnings.append("OVERLAPPING_MEMBERSHIP_RANGES")
    if ctx.invalid_rows:
        warnings.append("INVALID_MEMBERSHIP_ROWS")
    if ctx.source_completeness_rate < 1.0:
        warnings.append("INCOMPLETE_SOURCE_METADATA")
    return warnings


def _recommended_next_step(ctx: PitValidationContext, verdict: str) -> str:
    if verdict == "PIT_DATASET_MISSING":
        return "Add verified production data/historical_membership.csv with required schema and source metadata."
    if verdict == "PIT_DATASET_INVALID":
        return "Fix historical membership schema and required field completeness before replay-date validation."
    if verdict == "PIT_DATASET_SYNTHETIC_ONLY":
        return "Replace synthetic fixture with manually verified production membership before PIT gate review."
    if verdict == "PIT_DATASET_PARTIAL_WATCH":
        return "Close replay-date and ticker membership gaps before requesting PIT gate PASS review."
    return "Continue PIT validation monitoring; paper-readiness remains blocked until broader gates close."


def _field_is_blank(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def _universe_rows(ctx: PitValidationContext) -> pd.DataFrame:
    rows = ctx.frame[ctx.frame["universe"] == ctx.universe_name]
    return rows if not rows.empty else ctx.frame


def _replay_pit_status(rate: float) -> str:
    if rate >= 1.0:
        return "COVERED"
    if rate > 0.0:
        return "PARTIAL"
    return "MISSING"


def _replay_row(
    ctx: PitValidationContext,
    *,
    replay_date: str,
    expected: int,
    covered: int,
    missing_tickers: list[str],
    pit_status: str,
    note: str,
) -> dict[str, object]:
    missing_count = expected - covered
    rate = covered / expected if expected else 0.0
    return {
        "generated_at": ctx.generated_at,
        "replay_date": replay_date,
        "universe": ctx.universe_name,
        "expected_ticker_count": expected,
        "covered_ticker_count": covered,
        "missing_ticker_count": missing_count,
        "coverage_rate": round(rate, 4),
        "missing_tickers": ";".join(missing_tickers[:20]),
        "pit_coverage_status": pit_status,
        "diagnostic_note": note,
    }


def _issue_row(
    ctx: PitValidationContext,
    *,
    ticker: str,
    issue_type: str,
    severity: str,
    affected_rows: int,
    affected_dates: int,
    note: str,
) -> dict[str, object]:
    return {
        "generated_at": ctx.generated_at,
        "ticker": ticker,
        "universe": ctx.universe_name,
        "issue_type": issue_type,
        "severity": severity,
        "affected_rows": affected_rows,
        "affected_dates": affected_dates,
        "diagnostic_note": note,
    }


def _ticker_membership_status(
    *,
    ticker_rows: pd.DataFrame,
    replay_coverage_rate: float,
    sources: set[str],
) -> str:
    if count_overlapping_membership_rows(ticker_rows):
        return "OVERLAPPING"
    if any(pd.isna(ticker_rows["effective_from"]) | pd.isna(ticker_rows["effective_to"])):
        return "INVALID"
    if not sources or _sources_are_synthetic(sources):
        return "SOURCE_MISSING"
    if replay_coverage_rate >= 1.0:
        return "OK"
    if replay_coverage_rate > 0.0:
        return "PARTIAL"
    return "MISSING"


def _ticker_diagnostic(status: str, missing_dates: list[str]) -> str:
    if status == "OK":
        return "Membership covers all replay dates in evaluated range."
    if missing_dates:
        return f"Missing replay dates: {missing_dates[0]}..{missing_dates[-1]}."
    return f"Membership status={status}."


def _sources_are_synthetic(sources: set[str]) -> bool:
    lowered = {source.lower() for source in sources}
    return bool(lowered & SYNTHETIC_SOURCE_MARKERS)


def _format_ts(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return pd.Timestamp(value).date().isoformat()
