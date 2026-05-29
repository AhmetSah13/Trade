from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import DataExpansionReviewConfig, ScoringConfig
from .sector_mapping import load_universe_tickers

PIT_REQUIRED_FIELDS = (
    "ticker",
    "effective_from",
    "effective_to",
    "universe",
    "source",
    "source_as_of_date",
    "notes",
)

MEMBERSHIP_STATUS_MISSING = "MISSING"
MEMBERSHIP_STATUS_INVALID_SCHEMA = "INVALID_SCHEMA"
MEMBERSHIP_STATUS_VALID = "VALID"

GAP_COLUMNS = [
    "generated_at",
    "ticker",
    "universe",
    "gap_type",
    "affected_replay_dates",
    "first_missing_date",
    "last_missing_date",
    "diagnostic_note",
]

SYNTHETIC_SOURCE_MARKERS = frozenset(
    {
        "synthetic_fixture",
        "test_fixture",
        "fixture",
    }
)


def load_historical_membership_file(path: Path) -> tuple[pd.DataFrame, str, list[str]]:
    if not path.exists():
        return pd.DataFrame(), MEMBERSHIP_STATUS_MISSING, ["Historical membership file not found."]
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, ValueError) as exc:
        return pd.DataFrame(), MEMBERSHIP_STATUS_INVALID_SCHEMA, [f"Failed to read membership file: {exc}"]
    if frame.empty:
        return frame, MEMBERSHIP_STATUS_INVALID_SCHEMA, ["Historical membership file is empty."]
    normalized = frame.copy()
    normalized.columns = [str(column).strip().lower() for column in normalized.columns]
    missing_fields = [field for field in PIT_REQUIRED_FIELDS if field not in normalized.columns]
    if missing_fields:
        return normalized, MEMBERSHIP_STATUS_INVALID_SCHEMA, [f"Missing required fields: {', '.join(missing_fields)}"]
    normalized["ticker"] = normalized["ticker"].astype(str).str.strip().str.upper()
    normalized["universe"] = normalized["universe"].astype(str).str.strip()
    normalized["effective_from"] = pd.to_datetime(normalized["effective_from"], errors="coerce")
    normalized["effective_to"] = pd.to_datetime(normalized["effective_to"], errors="coerce")
    return normalized, MEMBERSHIP_STATUS_VALID, []


def membership_is_synthetic(frame: pd.DataFrame) -> bool:
    if frame.empty or "source" not in frame.columns:
        return False
    sources = {str(value).strip().lower() for value in frame["source"].dropna().unique()}
    return bool(sources & SYNTHETIC_SOURCE_MARKERS)


def count_invalid_rows(frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
    invalid = frame["ticker"].eq("") | frame["effective_from"].isna() | frame["effective_to"].isna()
    invalid |= frame["effective_from"] > frame["effective_to"]
    if "source" in frame.columns:
        invalid |= frame["source"].astype(str).str.strip().eq("")
    return int(invalid.sum())


def count_overlapping_membership_rows(frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
    overlaps = 0
    for (_, _), group in frame.groupby(["ticker", "universe"], sort=False):
        ordered = group.sort_values("effective_from")
        previous_to = None
        for _, row in ordered.iterrows():
            start = row["effective_from"]
            end = row["effective_to"]
            if previous_to is not None and start <= previous_to:
                overlaps += 1
            previous_to = end
    return overlaps


def ticker_active_on_date(frame: pd.DataFrame, ticker: str, universe: str, date: pd.Timestamp) -> bool:
    subset = frame[
        (frame["ticker"] == ticker.upper())
        & (frame["universe"] == universe)
        & (frame["effective_from"] <= date)
        & (frame["effective_to"] >= date)
    ]
    return not subset.empty


def compute_replay_dates(replay_scores_path: Path) -> list[str]:
    if not replay_scores_path.exists():
        return []
    frame = pd.read_csv(replay_scores_path)
    if frame.empty:
        return []
    date_col = "run_date" if "run_date" in frame.columns else "replay_date"
    if date_col not in frame.columns:
        return []
    dates = sorted({str(value) for value in frame[date_col].dropna().unique()})
    return dates


def build_historical_membership_quality_report(
    *,
    config: ScoringConfig,
    review_config: DataExpansionReviewConfig,
    generated_at: str,
    replay_dates: list[str] | None = None,
) -> dict[str, object]:
    membership_path = Path(review_config.historical_membership_file or "")
    frame, status, messages = load_historical_membership_file(membership_path)
    missing_fields = [field for field in PIT_REQUIRED_FIELDS if frame.empty or field not in frame.columns]

    if replay_dates is None:
        replay_dates = compute_replay_dates(config.output_dir / "historical_replay_scores.csv")

    universe_tickers = load_universe_tickers(config.ticker_file or Path(review_config.universe_file))
    universe_name = config.universe

    invalid_rows = count_invalid_rows(frame) if status == MEMBERSHIP_STATUS_VALID else 0
    overlaps = count_overlapping_membership_rows(frame) if status == MEMBERSHIP_STATUS_VALID else 0
    synthetic = membership_is_synthetic(frame) if status == MEMBERSHIP_STATUS_VALID else False

    ticker_coverage_rate = 0.0
    replay_date_coverage_rate = 0.0
    universe_coverage_rate = 0.0
    earliest_from = None
    latest_to = None
    missing_membership_tickers: list[str] = []

    if status == MEMBERSHIP_STATUS_VALID and not frame.empty:
        universe_rows = frame[frame["universe"] == universe_name]
        if universe_rows.empty:
            universe_rows = frame
        membership_tickers = sorted(set(universe_rows["ticker"].astype(str).str.upper()))
        missing_membership_tickers = sorted(
            ticker for ticker in universe_tickers if ticker not in membership_tickers
        )
        ticker_coverage_rate = (
            (len(universe_tickers) - len(missing_membership_tickers)) / len(universe_tickers)
            if universe_tickers
            else 0.0
        )
        universe_coverage_rate = (
            len(membership_tickers) / len(universe_tickers) if universe_tickers else 0.0
        )
        earliest_from = universe_rows["effective_from"].min()
        latest_to = universe_rows["effective_to"].max()
        if replay_dates:
            covered_dates = 0
            for date_str in replay_dates:
                date = pd.Timestamp(date_str)
                if any(
                    ticker_active_on_date(universe_rows, ticker, universe_name, date)
                    for ticker in universe_tickers
                ):
                    covered_dates += 1
            replay_date_coverage_rate = covered_dates / len(replay_dates)

    pit_gate_status = _resolve_pit_gate_status(
        status=status,
        synthetic=synthetic,
        ticker_coverage_rate=ticker_coverage_rate,
        replay_date_coverage_rate=replay_date_coverage_rate,
        invalid_rows=invalid_rows,
        overlaps=overlaps,
    )
    survivorship_risk_status = _resolve_survivorship_status(
        status=status,
        synthetic=synthetic,
        pit_gate_status=pit_gate_status,
    )

    return {
        "generated_at": generated_at,
        "historical_membership_file": str(membership_path),
        "historical_membership_status": status,
        "schema_valid": status == MEMBERSHIP_STATUS_VALID,
        "required_fields": list(PIT_REQUIRED_FIELDS),
        "missing_fields": missing_fields,
        "row_count": int(len(frame)),
        "ticker_coverage_rate": round(ticker_coverage_rate, 4),
        "replay_date_coverage_rate": round(replay_date_coverage_rate, 4),
        "universe_coverage_rate": round(universe_coverage_rate, 4),
        "earliest_effective_from": _format_ts(earliest_from),
        "latest_effective_to": _format_ts(latest_to),
        "invalid_rows_count": invalid_rows,
        "overlapping_membership_rows_count": overlaps,
        "missing_membership_tickers": missing_membership_tickers[:50],
        "pit_gate_status": pit_gate_status,
        "survivorship_risk_status": survivorship_risk_status,
        "limitations": _membership_limitations(status=status, synthetic=synthetic, messages=messages),
        "recommended_next_actions": _membership_next_actions(status=status, synthetic=synthetic),
    }


def build_pit_membership_gap_report(
    *,
    config: ScoringConfig,
    review_config: DataExpansionReviewConfig,
    generated_at: str,
    replay_dates: list[str] | None = None,
) -> pd.DataFrame:
    membership_path = Path(review_config.historical_membership_file or "")
    frame, status, _ = load_historical_membership_file(membership_path)
    if replay_dates is None:
        replay_dates = compute_replay_dates(config.output_dir / "historical_replay_scores.csv")

    rows: list[dict[str, object]] = []
    if status != MEMBERSHIP_STATUS_VALID:
        rows.append(
            {
                "generated_at": generated_at,
                "ticker": "",
                "universe": config.universe,
                "gap_type": "MISSING_TICKER_MEMBERSHIP",
                "affected_replay_dates": len(replay_dates),
                "first_missing_date": replay_dates[0] if replay_dates else "",
                "last_missing_date": replay_dates[-1] if replay_dates else "",
                "diagnostic_note": f"Historical membership status={status}.",
            }
        )
        return pd.DataFrame(rows, columns=GAP_COLUMNS)

    universe_name = config.universe
    universe_rows = frame[frame["universe"] == universe_name]
    if universe_rows.empty:
        universe_rows = frame
    universe_tickers = load_universe_tickers(config.ticker_file or Path(review_config.universe_file))

    for ticker in universe_tickers:
        ticker_rows = universe_rows[universe_rows["ticker"] == ticker]
        if ticker_rows.empty:
            rows.append(
                {
                    "generated_at": generated_at,
                    "ticker": ticker,
                    "universe": universe_name,
                    "gap_type": "MISSING_TICKER_MEMBERSHIP",
                    "affected_replay_dates": len(replay_dates),
                    "first_missing_date": replay_dates[0] if replay_dates else "",
                    "last_missing_date": replay_dates[-1] if replay_dates else "",
                    "diagnostic_note": "Ticker absent from historical membership file.",
                }
            )
            continue

        missing_dates = [
            date_str
            for date_str in replay_dates
            if not ticker_active_on_date(universe_rows, ticker, universe_name, pd.Timestamp(date_str))
        ]
        if missing_dates:
            rows.append(
                {
                    "generated_at": generated_at,
                    "ticker": ticker,
                    "universe": universe_name,
                    "gap_type": "MISSING_DATE_COVERAGE",
                    "affected_replay_dates": len(missing_dates),
                    "first_missing_date": missing_dates[0],
                    "last_missing_date": missing_dates[-1],
                    "diagnostic_note": "Membership rows do not cover all replay dates.",
                }
            )
        else:
            rows.append(
                {
                    "generated_at": generated_at,
                    "ticker": ticker,
                    "universe": universe_name,
                    "gap_type": "OK",
                    "affected_replay_dates": 0,
                    "first_missing_date": "",
                    "last_missing_date": "",
                    "diagnostic_note": "Membership covers replay dates in evaluated range.",
                }
            )

        for _, row in ticker_rows.iterrows():
            if pd.isna(row["effective_from"]) or pd.isna(row["effective_to"]):
                rows.append(
                    {
                        "generated_at": generated_at,
                        "ticker": ticker,
                        "universe": universe_name,
                        "gap_type": "INVALID_EFFECTIVE_RANGE",
                        "affected_replay_dates": 0,
                        "first_missing_date": "",
                        "last_missing_date": "",
                        "diagnostic_note": "effective_from/effective_to missing or invalid.",
                    }
                )
            if "source" in row and str(row.get("source", "")).strip() == "":
                rows.append(
                    {
                        "generated_at": generated_at,
                        "ticker": ticker,
                        "universe": universe_name,
                        "gap_type": "SOURCE_MISSING",
                        "affected_replay_dates": 0,
                        "first_missing_date": "",
                        "last_missing_date": "",
                        "diagnostic_note": "Membership source metadata missing.",
                    }
                )

    overlap_count = count_overlapping_membership_rows(universe_rows)
    if overlap_count:
        rows.append(
            {
                "generated_at": generated_at,
                "ticker": "",
                "universe": universe_name,
                "gap_type": "OVERLAPPING_MEMBERSHIP",
                "affected_replay_dates": overlap_count,
                "first_missing_date": "",
                "last_missing_date": "",
                "diagnostic_note": f"Detected {overlap_count} overlapping membership row(s).",
            }
        )

    if not rows:
        rows.append(
            {
                "generated_at": generated_at,
                "ticker": "",
                "universe": universe_name,
                "gap_type": "MISSING_TICKER_MEMBERSHIP",
                "affected_replay_dates": 0,
                "first_missing_date": "",
                "last_missing_date": "",
                "diagnostic_note": "No membership rows available.",
            }
        )
    return pd.DataFrame(rows, columns=GAP_COLUMNS)


def build_data_readiness_gate_report(
    *,
    generated_at: str,
    sector_quality_report: dict[str, object],
    membership_quality_report: dict[str, object],
    inputs: dict[str, object],
) -> dict[str, object]:
    sector_gate = _sector_mapping_gate_status(sector_quality_report)
    pit_gate = str(membership_quality_report.get("pit_gate_status", "BLOCKED"))
    pit_report = inputs.get("point_in_time_report")
    if not isinstance(pit_report, dict):
        pit_report = {}

    market_data_gate = "WATCH"
    if pit_report.get("market_data_missing_count", 0):
        market_data_gate = "WATCH"
    benchmark_gate = "PASS" if pit_report.get("benchmark_available", True) else "WATCH"
    fundamental_gate = "NOT_APPLICABLE"
    execution_friction_gate = "BLOCKED"

    blockers: list[str] = []
    warnings: list[str] = []
    if pit_gate == "BLOCKED":
        blockers.append("PIT_MEMBERSHIP_NOT_READY")
    if sector_gate == "BLOCKED":
        blockers.append("SECTOR_MAPPING_INSUFFICIENT")
    if execution_friction_gate == "BLOCKED":
        blockers.append("EXECUTION_FRICTION_NOT_MODELED")
    if sector_quality_report.get("primary_observation_unknown_count", 0):
        warnings.append("PRIMARY_OBSERVATION_UNKNOWN_SECTORS")

    overall = "WATCH"
    if blockers:
        overall = "BLOCKED"

    return {
        "generated_at": generated_at,
        "overall_data_readiness_status": overall,
        "sector_mapping_gate": sector_gate,
        "pit_membership_gate": pit_gate,
        "market_data_gate": market_data_gate,
        "benchmark_data_gate": benchmark_gate,
        "fundamental_data_gate": fundamental_gate,
        "execution_friction_gate": execution_friction_gate,
        "paper_readiness_impact": "still_not_paper_ready",
        "blockers": blockers,
        "warnings": warnings,
        "pass_conditions": [
            "Historical membership file present with valid schema and non-synthetic source metadata.",
            "Sector mapping coverage >= 0.80 with primary observation basket fully mapped.",
            "Replay date membership coverage spans historical replay range.",
            "Execution friction model remains out of scope for this data milestone.",
        ],
        "recommended_next_big_step": (
            "Populate production historical_membership.csv and validate replay-date coverage "
            "before discussing paper-readiness again."
        ),
        "do_not_do_next": [
            "Do not treat improved sector mapping as paper-ready authorization.",
            "Do not enable live or broker integration from data readiness outputs.",
            "Do not switch production scoring based on partial PIT coverage.",
        ],
    }


def _resolve_pit_gate_status(
    *,
    status: str,
    synthetic: bool,
    ticker_coverage_rate: float,
    replay_date_coverage_rate: float,
    invalid_rows: int,
    overlaps: int,
) -> str:
    if status in {MEMBERSHIP_STATUS_MISSING, MEMBERSHIP_STATUS_INVALID_SCHEMA}:
        return "BLOCKED"
    if synthetic:
        return "BLOCKED"
    if invalid_rows or overlaps:
        return "BLOCKED"
    if ticker_coverage_rate >= 0.95 and replay_date_coverage_rate >= 0.95:
        return "WATCH"
    if ticker_coverage_rate >= 0.70:
        return "WATCH"
    return "BLOCKED"


def _resolve_survivorship_status(*, status: str, synthetic: bool, pit_gate_status: str) -> str:
    if status != MEMBERSHIP_STATUS_VALID or synthetic:
        return "NOT_CONTROLLED"
    if pit_gate_status == "WATCH":
        return "PARTIALLY_CONTROLLED"
    return "NOT_CONTROLLED"


def _sector_mapping_gate_status(sector_quality_report: dict[str, object]) -> str:
    coverage = float(sector_quality_report.get("coverage_rate", 0) or 0)
    primary_unknown = int(sector_quality_report.get("primary_observation_unknown_count", 0) or 0)
    if coverage >= 0.85 and primary_unknown == 0:
        return "PASS"
    if coverage >= 0.60:
        return "WATCH"
    return "BLOCKED"


def _format_ts(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return pd.Timestamp(value).date().isoformat()


def _membership_limitations(*, status: str, synthetic: bool, messages: list[str]) -> list[str]:
    limitations = list(messages)
    limitations.append("This step validates membership schema and coverage; it is not full PIT reconstruction.")
    if status == MEMBERSHIP_STATUS_MISSING:
        limitations.append("Production historical membership file is not present; PIT gate remains BLOCKED.")
    if synthetic:
        limitations.append("Synthetic/test membership sources cannot unlock production PIT gate.")
    return limitations


def _membership_next_actions(*, status: str, synthetic: bool) -> list[str]:
    if status == MEMBERSHIP_STATUS_MISSING:
        return [
            "Add data/historical_membership.csv using the required schema.",
            "Keep point_in_time_mode on local_snapshot until production membership is validated.",
        ]
    if status == MEMBERSHIP_STATUS_INVALID_SCHEMA:
        return ["Fix historical membership schema to include all required fields."]
    if synthetic:
        return ["Replace synthetic fixture with manually verified production membership before PIT gate review."]
    return ["Validate replay-date coverage and missing membership tickers before changing PIT mode."]
