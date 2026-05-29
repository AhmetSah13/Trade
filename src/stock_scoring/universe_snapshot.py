from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .config import ScoringConfig, UniverseTrackingConfig
from .market_data_loader import load_ohlcv_csv

MODE_LOCAL_SNAPSHOT = "local_snapshot"
MODE_HISTORICAL_MEMBERSHIP_FILE = "historical_membership_file"

PIT_LOCAL_SNAPSHOT_ONLY = "LOCAL_SNAPSHOT_ONLY"
PIT_HISTORICAL_CONFIGURED = "HISTORICAL_MEMBERSHIP_CONFIGURED"
PIT_HISTORICAL_MISSING = "HISTORICAL_MEMBERSHIP_MISSING"
PIT_INVALID_HISTORICAL = "INVALID_HISTORICAL_MEMBERSHIP"

SURVIVORSHIP_NOT_CONTROLLED = "NOT_CONTROLLED"
SURVIVORSHIP_PARTIAL = "PARTIALLY_CONTROLLED"
SURVIVORSHIP_CONTROLLED = "CONTROLLED_BY_HISTORICAL_MEMBERSHIP"

LOCAL_SNAPSHOT_LIMITATIONS = [
    "Current universe is a local static snapshot.",
    "Historical index membership is not available.",
    "Results may contain survivorship bias.",
    "This does not demonstrate full historical point-in-time reconstruction.",
]

RECOMMENDED_NEXT_STEPS_LOCAL = [
    "Add a historical index membership dataset with ticker and as_of_date columns.",
    "Set universe_tracking.point_in_time_mode to historical_membership_file when ready.",
    "Document universe_as_of_date for each research run.",
]

RECOMMENDED_NEXT_STEPS_HISTORICAL = [
    "Validate historical membership coverage for each run_date.",
    "Align universe_as_of_date with the membership snapshot date.",
    "Review tickers missing from market data separately from membership gaps.",
]


def normalize_tickers(tickers: list[str]) -> list[str]:
    cleaned = [str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()]
    return sorted(dict.fromkeys(cleaned))


def ticker_hash(tickers: list[str]) -> str:
    normalized = normalize_tickers(tickers)
    payload = ",".join(normalized)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def market_data_availability(
    tickers: list[str],
    market_data: dict[str, pd.DataFrame] | None,
    data_dir: Path,
) -> tuple[list[str], list[str]]:
    normalized = normalize_tickers(tickers)
    available: list[str] = []
    missing: list[str] = []
    for ticker in normalized:
        frame = (market_data or {}).get(ticker)
        if frame is None:
            frame = load_ohlcv_csv(data_dir / f"{ticker}.csv")
        if frame is not None and not frame.empty:
            available.append(ticker)
        else:
            missing.append(ticker)
    return available, missing


def benchmark_is_available(benchmark_df: pd.DataFrame | None) -> bool:
    return benchmark_df is not None and not benchmark_df.empty


def build_universe_tracking(
    config: ScoringConfig,
    tickers: list[str],
    model_metadata: dict,
    market_data: dict[str, pd.DataFrame] | None = None,
    benchmark_df: pd.DataFrame | None = None,
) -> tuple[dict, dict, dict[str, str]]:
    tracking = config.universe_tracking
    normalized = normalize_tickers(tickers)
    run_date = str(model_metadata.get("run_date", ""))
    generated_at = str(model_metadata.get("generated_at", ""))
    available, missing = market_data_availability(normalized, market_data, config.data_dir)
    benchmark_available = benchmark_is_available(benchmark_df)

    pit_status, survivorship_status, historical_available, historical_path, warnings = _resolve_statuses(
        tracking,
        normalized,
    )

    limitations = list(LOCAL_SNAPSHOT_LIMITATIONS)
    if pit_status == PIT_HISTORICAL_CONFIGURED:
        limitations = [
            "Historical membership file is configured for transparency checks.",
            "Membership coverage should be validated for each run_date.",
            "Local market-data availability remains separate from membership control.",
        ]

    snapshot = {
        "generated_at": generated_at,
        "run_date": run_date,
        "universe": config.universe,
        "universe_display_name": config.universe_display_name or config.universe,
        "universe_note": config.universe_note,
        "universe_source": str(tracking.universe_source),
        "universe_as_of_date": tracking.universe_as_of_date,
        "point_in_time_mode": tracking.point_in_time_mode,
        "point_in_time_status": pit_status,
        "survivorship_risk_status": survivorship_status,
        "ticker_count": len(normalized),
        "tickers": normalized,
        "ticker_hash": ticker_hash(normalized),
        "missing_from_market_data": missing,
        "available_in_market_data": available,
        "benchmark": config.benchmark,
        "benchmark_available": benchmark_available,
        "limitations": limitations,
    }

    report = {
        "generated_at": generated_at,
        "run_date": run_date,
        "universe": config.universe,
        "point_in_time_mode": tracking.point_in_time_mode,
        "point_in_time_status": pit_status,
        "survivorship_risk_status": survivorship_status,
        "historical_membership_file": historical_path,
        "historical_membership_available": historical_available,
        "ticker_count": len(normalized),
        "market_data_available_count": len(available),
        "market_data_missing_count": len(missing),
        "benchmark_available": benchmark_available,
        "warnings": warnings,
        "limitations": limitations,
        "recommended_next_steps": (
            list(RECOMMENDED_NEXT_STEPS_HISTORICAL)
            if pit_status == PIT_HISTORICAL_CONFIGURED
            else list(RECOMMENDED_NEXT_STEPS_LOCAL)
        ),
    }

    metadata_fields = {
        "point_in_time_status": pit_status,
        "survivorship_risk_status": survivorship_status,
        "universe_tracking_mode": tracking.point_in_time_mode,
    }
    return snapshot, report, metadata_fields


def update_universe_tracking_exports(
    config: ScoringConfig,
    tickers: list[str],
    model_metadata: dict,
    market_data: dict[str, pd.DataFrame] | None = None,
    benchmark_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Path], dict[str, str]]:
    tracking = config.universe_tracking
    snapshot_path = _resolve_output_path(config.output_dir, tracking.output_snapshot_file)
    report_path = _resolve_output_path(config.output_dir, tracking.output_report_file)

    if not tracking.enabled:
        empty_snapshot = _empty_disabled_snapshot(config, model_metadata)
        empty_report = _empty_disabled_report(config, model_metadata)
        write_universe_snapshot(snapshot_path, empty_snapshot)
        write_point_in_time_report(report_path, empty_report)
        return {
            "universe_snapshot": snapshot_path,
            "point_in_time_report": report_path,
        }, {}

    snapshot, report, metadata_fields = build_universe_tracking(
        config,
        tickers,
        model_metadata,
        market_data,
        benchmark_df,
    )
    write_universe_snapshot(snapshot_path, snapshot)
    write_point_in_time_report(report_path, report)
    return {
        "universe_snapshot": snapshot_path,
        "point_in_time_report": report_path,
    }, metadata_fields


def write_universe_snapshot(path: Path, snapshot: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return path


def write_point_in_time_report(path: Path, report: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def _resolve_statuses(
    tracking: UniverseTrackingConfig,
    universe_tickers: list[str],
) -> tuple[str, str, bool, str | None, list[str]]:
    warnings: list[str] = []
    historical_path = tracking.historical_membership_file
    historical_available = False

    if tracking.point_in_time_mode == MODE_LOCAL_SNAPSHOT:
        if historical_path:
            warnings.append(
                "historical_membership_file is configured but point_in_time_mode is local_snapshot; "
                "historical membership is not applied."
            )
        return PIT_LOCAL_SNAPSHOT_ONLY, SURVIVORSHIP_NOT_CONTROLLED, False, historical_path, warnings

    if tracking.point_in_time_mode != MODE_HISTORICAL_MEMBERSHIP_FILE:
        warnings.append(f"Unknown point_in_time_mode '{tracking.point_in_time_mode}'; using local snapshot semantics.")
        return PIT_LOCAL_SNAPSHOT_ONLY, SURVIVORSHIP_NOT_CONTROLLED, False, historical_path, warnings

    if not historical_path:
        warnings.append("historical_membership_file is not configured.")
        return PIT_HISTORICAL_MISSING, SURVIVORSHIP_NOT_CONTROLLED, False, None, warnings

    path = Path(historical_path)
    if not path.exists():
        warnings.append(f"Historical membership file not found: {path}")
        return PIT_HISTORICAL_MISSING, SURVIVORSHIP_NOT_CONTROLLED, False, str(path), warnings

    loaded = _load_historical_membership(path, tracking.universe_as_of_date)
    if loaded["status"] == "invalid":
        warnings.append("Historical membership file schema is invalid (ticker column required).")
        return PIT_INVALID_HISTORICAL, SURVIVORSHIP_NOT_CONTROLLED, False, str(path), warnings

    historical_available = True
    membership_tickers = loaded["tickers"]
    missing_membership = [ticker for ticker in universe_tickers if ticker not in membership_tickers]
    if missing_membership:
        warnings.append(
            f"{len(missing_membership)} universe ticker(s) are not present in the historical membership snapshot."
        )
        survivorship = SURVIVORSHIP_PARTIAL
    else:
        survivorship = SURVIVORSHIP_CONTROLLED
    return PIT_HISTORICAL_CONFIGURED, survivorship, historical_available, str(path), warnings


def _load_historical_membership(path: Path, universe_as_of_date: str | None) -> dict:
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, ValueError):
        return {"status": "invalid", "tickers": set()}
    if frame.empty:
        return {"status": "valid", "tickers": set()}
    normalized = frame.copy()
    normalized.columns = [str(column).strip().lower() for column in normalized.columns]
    if "ticker" not in normalized.columns:
        return {"status": "invalid", "tickers": set()}
    if "as_of_date" in normalized.columns and universe_as_of_date:
        normalized["as_of_date"] = normalized["as_of_date"].astype(str)
        normalized = normalized[normalized["as_of_date"] == str(universe_as_of_date)]
    if "in_universe" in normalized.columns:
        normalized["in_universe"] = normalized["in_universe"].astype(str).str.lower().isin(
            {"1", "true", "yes", "y"}
        )
        normalized = normalized[normalized["in_universe"]]
    tickers = normalize_tickers(normalized["ticker"].astype(str).tolist())
    return {"status": "valid", "tickers": set(tickers)}


def _empty_disabled_snapshot(config: ScoringConfig, model_metadata: dict) -> dict:
    return {
        "generated_at": str(model_metadata.get("generated_at", "")),
        "run_date": str(model_metadata.get("run_date", "")),
        "universe": config.universe,
        "universe_display_name": config.universe_display_name or config.universe,
        "universe_note": config.universe_note,
        "universe_source": str(config.universe_tracking.universe_source),
        "universe_as_of_date": config.universe_tracking.universe_as_of_date,
        "point_in_time_mode": config.universe_tracking.point_in_time_mode,
        "point_in_time_status": PIT_LOCAL_SNAPSHOT_ONLY,
        "survivorship_risk_status": SURVIVORSHIP_NOT_CONTROLLED,
        "ticker_count": 0,
        "tickers": [],
        "ticker_hash": ticker_hash([]),
        "missing_from_market_data": [],
        "available_in_market_data": [],
        "benchmark": config.benchmark,
        "benchmark_available": False,
        "limitations": ["Universe tracking is disabled in configuration."],
    }


def _empty_disabled_report(config: ScoringConfig, model_metadata: dict) -> dict:
    return {
        "generated_at": str(model_metadata.get("generated_at", "")),
        "run_date": str(model_metadata.get("run_date", "")),
        "universe": config.universe,
        "point_in_time_mode": config.universe_tracking.point_in_time_mode,
        "point_in_time_status": PIT_LOCAL_SNAPSHOT_ONLY,
        "survivorship_risk_status": SURVIVORSHIP_NOT_CONTROLLED,
        "historical_membership_file": config.universe_tracking.historical_membership_file,
        "historical_membership_available": False,
        "ticker_count": 0,
        "market_data_available_count": 0,
        "market_data_missing_count": 0,
        "benchmark_available": False,
        "warnings": ["Universe tracking is disabled in configuration."],
        "limitations": ["Universe tracking is disabled in configuration."],
        "recommended_next_steps": list(RECOMMENDED_NEXT_STEPS_LOCAL),
    }


def _resolve_output_path(output_dir: Path, configured: str) -> Path:
    path = Path(configured)
    if path.is_absolute():
        return path
    if len(path.parts) == 1:
        return output_dir / path
    return path
