from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import FundamentalDataConfig, ScoringConfig

STATUS_AVAILABLE = "AVAILABLE"
STATUS_PARTIAL = "PARTIAL"
STATUS_MISSING_INPUT_FILE = "MISSING_INPUT_FILE"
STATUS_MISSING_TICKER_DATA = "MISSING_TICKER_DATA"
STATUS_INVALID_INPUT_SCHEMA = "INVALID_INPUT_SCHEMA"

INPUT_STATUS_MISSING_FILE = "MISSING_INPUT_FILE"
INPUT_STATUS_INVALID_SCHEMA = "INVALID_INPUT_SCHEMA"
INPUT_STATUS_LOADED = "LOADED"
INPUT_STATUS_DISABLED = "DISABLED"

FUNDAMENTAL_SNAPSHOT_COLUMNS = [
    "run_date",
    "universe",
    "universe_display_name",
    "benchmark",
    "ticker",
    "has_fundamental_data",
    "fundamental_data_status",
    "as_of_date",
    "source",
    "market_cap",
    "pe_ratio",
    "forward_pe",
    "price_to_sales",
    "price_to_book",
    "revenue_growth",
    "eps_growth",
    "gross_margin",
    "operating_margin",
    "free_cash_flow_yield",
    "debt_to_equity",
    "roe",
    "missing_fundamental_fields",
]

FUNDAMENTAL_METRIC_COLUMNS = [
    "as_of_date",
    "source",
    "market_cap",
    "pe_ratio",
    "forward_pe",
    "price_to_sales",
    "price_to_book",
    "revenue_growth",
    "eps_growth",
    "gross_margin",
    "operating_margin",
    "free_cash_flow_yield",
    "debt_to_equity",
    "roe",
]

READ_ONLY_LIMITATIONS = [
    "Fundamental data is read-only enrichment and does not affect final_score or labels.",
    "Optional local input file; no network fetch is performed during export.",
    "Missing metrics are reported explicitly and are not imputed.",
]


def update_fundamental_exports(
    config: ScoringConfig,
    scores_df: pd.DataFrame,
    model_metadata: dict,
) -> dict[str, Path]:
    fundamental_config = config.fundamental_data
    snapshot_path = _resolve_output_path(config.output_dir, fundamental_config.output_snapshot_file)
    coverage_path = _resolve_output_path(config.output_dir, fundamental_config.coverage_report_file)
    if not fundamental_config.enabled:
        snapshot = _empty_snapshot_frame()
        coverage = _disabled_coverage_report(config, fundamental_config, scores_df, model_metadata)
        write_fundamental_snapshot(snapshot_path, snapshot)
        write_fundamental_coverage_report(coverage_path, coverage)
        return {"fundamental_snapshot": snapshot_path, "fundamental_coverage_report": coverage_path}

    snapshot, coverage = build_fundamental_exports(config, scores_df, model_metadata, fundamental_config)
    write_fundamental_snapshot(snapshot_path, snapshot)
    write_fundamental_coverage_report(coverage_path, coverage)
    return {"fundamental_snapshot": snapshot_path, "fundamental_coverage_report": coverage_path}


def build_fundamental_exports(
    config: ScoringConfig,
    scores_df: pd.DataFrame,
    model_metadata: dict,
    fundamental_config: FundamentalDataConfig,
) -> tuple[pd.DataFrame, dict]:
    run_date = str(scores_df["run_date"].iloc[0]) if not scores_df.empty else str(model_metadata.get("run_date", ""))
    universe = str(scores_df["universe"].iloc[0]) if not scores_df.empty else config.universe
    universe_display_name = (
        str(scores_df["universe_display_name"].iloc[0])
        if not scores_df.empty
        else (config.universe_display_name or config.universe)
    )
    benchmark = str(scores_df["benchmark"].iloc[0]) if not scores_df.empty else config.benchmark
    tickers = sorted({str(value) for value in scores_df["ticker"].dropna().unique()})

    input_path = Path(fundamental_config.input_file)
    if not input_path.exists():
        snapshot = _snapshot_for_missing_input(
            tickers,
            run_date=run_date,
            universe=universe,
            universe_display_name=universe_display_name,
            benchmark=benchmark,
        )
        coverage = _coverage_report(
            run_date=run_date,
            universe=universe,
            universe_display_name=universe_display_name,
            benchmark=benchmark,
            input_file=str(input_path),
            input_status=INPUT_STATUS_MISSING_FILE,
            snapshot=snapshot,
            data_sources=[],
        )
        return snapshot, coverage

    loaded = _load_fundamental_input(input_path)
    if loaded["input_status"] == INPUT_STATUS_INVALID_SCHEMA:
        snapshot = _snapshot_for_invalid_schema(
            tickers,
            run_date=run_date,
            universe=universe,
            universe_display_name=universe_display_name,
            benchmark=benchmark,
        )
        coverage = _coverage_report(
            run_date=run_date,
            universe=universe,
            universe_display_name=universe_display_name,
            benchmark=benchmark,
            input_file=str(input_path),
            input_status=INPUT_STATUS_INVALID_SCHEMA,
            snapshot=snapshot,
            data_sources=[],
        )
        return snapshot, coverage

    snapshot = _build_snapshot_from_input(
        tickers=tickers,
        fundamentals=loaded["frame"],
        run_date=run_date,
        universe=universe,
        universe_display_name=universe_display_name,
        benchmark=benchmark,
    )
    coverage = _coverage_report(
        run_date=run_date,
        universe=universe,
        universe_display_name=universe_display_name,
        benchmark=benchmark,
        input_file=str(input_path),
        input_status=INPUT_STATUS_LOADED,
        snapshot=snapshot,
        data_sources=sorted({str(value) for value in snapshot["source"].dropna().unique() if str(value)}),
    )
    return snapshot, coverage


def write_fundamental_snapshot(path: Path, snapshot_df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = snapshot_df.copy()
    if out.empty:
        out = _empty_snapshot_frame()
    for column in FUNDAMENTAL_SNAPSHOT_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[FUNDAMENTAL_SNAPSHOT_COLUMNS]
    out.to_csv(path, index=False)
    return path


def write_fundamental_coverage_report(path: Path, report: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def _load_fundamental_input(path: Path) -> dict:
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, ValueError):
        return {"input_status": INPUT_STATUS_INVALID_SCHEMA, "frame": pd.DataFrame()}
    if frame.empty:
        return {"input_status": INPUT_STATUS_LOADED, "frame": frame}
    normalized = _normalize_columns(frame)
    if "ticker" not in normalized.columns:
        return {"input_status": INPUT_STATUS_INVALID_SCHEMA, "frame": pd.DataFrame()}
    normalized["ticker"] = normalized["ticker"].astype(str).str.strip()
    normalized = normalized.dropna(subset=["ticker"])
    normalized = normalized.drop_duplicates(subset=["ticker"], keep="last")
    return {"input_status": INPUT_STATUS_LOADED, "frame": normalized}


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.copy()
    renamed.columns = [str(column).strip().lower() for column in renamed.columns]
    return renamed


def _build_snapshot_from_input(
    *,
    tickers: list[str],
    fundamentals: pd.DataFrame,
    run_date: str,
    universe: str,
    universe_display_name: str,
    benchmark: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    indexed = fundamentals.set_index("ticker", drop=False) if not fundamentals.empty else pd.DataFrame()

    for ticker in tickers:
        if fundamentals.empty or ticker not in indexed.index:
            rows.append(
                _snapshot_row(
                    ticker=ticker,
                    run_date=run_date,
                    universe=universe,
                    universe_display_name=universe_display_name,
                    benchmark=benchmark,
                    status=STATUS_MISSING_TICKER_DATA,
                    metrics={},
                )
            )
            continue

        source_row = indexed.loc[ticker]
        if isinstance(source_row, pd.DataFrame):
            source_row = source_row.iloc[-1]
        metrics = {column: source_row.get(column, pd.NA) for column in FUNDAMENTAL_METRIC_COLUMNS}
        missing_fields = _missing_fields(metrics)
        if not missing_fields:
            status = STATUS_AVAILABLE
        else:
            status = STATUS_PARTIAL if _has_any_metric(metrics) else STATUS_MISSING_TICKER_DATA
        rows.append(
            _snapshot_row(
                ticker=ticker,
                run_date=run_date,
                universe=universe,
                universe_display_name=universe_display_name,
                benchmark=benchmark,
                status=status,
                metrics=metrics,
            )
        )

    if not rows:
        return _empty_snapshot_frame()
    return pd.DataFrame(rows, columns=FUNDAMENTAL_SNAPSHOT_COLUMNS)


def _snapshot_for_missing_input(
    tickers: list[str],
    *,
    run_date: str,
    universe: str,
    universe_display_name: str,
    benchmark: str,
) -> pd.DataFrame:
    rows = [
        _snapshot_row(
            ticker=ticker,
            run_date=run_date,
            universe=universe,
            universe_display_name=universe_display_name,
            benchmark=benchmark,
            status=STATUS_MISSING_INPUT_FILE,
            metrics={},
        )
        for ticker in tickers
    ]
    if not rows:
        return _empty_snapshot_frame()
    return pd.DataFrame(rows, columns=FUNDAMENTAL_SNAPSHOT_COLUMNS)


def _snapshot_for_invalid_schema(
    tickers: list[str],
    *,
    run_date: str,
    universe: str,
    universe_display_name: str,
    benchmark: str,
) -> pd.DataFrame:
    rows = [
        _snapshot_row(
            ticker=ticker,
            run_date=run_date,
            universe=universe,
            universe_display_name=universe_display_name,
            benchmark=benchmark,
            status=STATUS_INVALID_INPUT_SCHEMA,
            metrics={},
        )
        for ticker in tickers
    ]
    if not rows:
        return _empty_snapshot_frame()
    return pd.DataFrame(rows, columns=FUNDAMENTAL_SNAPSHOT_COLUMNS)


def _snapshot_row(
    *,
    ticker: str,
    run_date: str,
    universe: str,
    universe_display_name: str,
    benchmark: str,
    status: str,
    metrics: dict[str, object],
) -> dict[str, object]:
    missing_fields = _missing_fields(metrics)
    has_data = status in {STATUS_AVAILABLE, STATUS_PARTIAL}
    row: dict[str, object] = {
        "run_date": run_date,
        "universe": universe,
        "universe_display_name": universe_display_name,
        "benchmark": benchmark,
        "ticker": ticker,
        "has_fundamental_data": has_data,
        "fundamental_data_status": status,
        "missing_fundamental_fields": "; ".join(missing_fields) if missing_fields else "",
    }
    for column in FUNDAMENTAL_METRIC_COLUMNS:
        row[column] = metrics.get(column, pd.NA)
    return row


def _missing_fields(metrics: dict[str, object]) -> list[str]:
    return [column for column in FUNDAMENTAL_METRIC_COLUMNS if _is_missing(metrics.get(column))]


def _has_any_metric(metrics: dict[str, object]) -> bool:
    return any(not _is_missing(value) for value in metrics.values())


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return bool(pd.isna(value))


def _coverage_report(
    *,
    run_date: str,
    universe: str,
    universe_display_name: str,
    benchmark: str,
    input_file: str,
    input_status: str,
    snapshot: pd.DataFrame,
    data_sources: list[str],
) -> dict:
    ticker_count = int(len(snapshot))
    available_count = int((snapshot["fundamental_data_status"] == STATUS_AVAILABLE).sum()) if ticker_count else 0
    partial_count = int((snapshot["fundamental_data_status"] == STATUS_PARTIAL).sum()) if ticker_count else 0
    missing_count = int(
        snapshot["fundamental_data_status"].isin(
            {STATUS_MISSING_TICKER_DATA, STATUS_MISSING_INPUT_FILE, STATUS_INVALID_INPUT_SCHEMA}
        ).sum()
    ) if ticker_count else 0
    covered = available_count + partial_count
    coverage_rate = float(covered / ticker_count) if ticker_count else 0.0
    missing_tickers = (
        snapshot.loc[
            snapshot["fundamental_data_status"].isin(
                {STATUS_MISSING_TICKER_DATA, STATUS_MISSING_INPUT_FILE, STATUS_INVALID_INPUT_SCHEMA}
            ),
            "ticker",
        ]
        .astype(str)
        .tolist()
    )
    missing_field_counts = _missing_field_counts(snapshot)
    return {
        "run_date": run_date,
        "universe": universe,
        "universe_display_name": universe_display_name,
        "benchmark": benchmark,
        "input_file": input_file,
        "input_status": input_status,
        "ticker_count": ticker_count,
        "available_count": available_count,
        "partial_count": partial_count,
        "missing_count": missing_count,
        "coverage_rate": coverage_rate,
        "missing_tickers": missing_tickers,
        "missing_field_counts": missing_field_counts,
        "data_sources": data_sources,
        "limitations": list(READ_ONLY_LIMITATIONS),
    }


def _missing_field_counts(snapshot: pd.DataFrame) -> dict[str, int]:
    counts = {column: 0 for column in FUNDAMENTAL_METRIC_COLUMNS}
    if snapshot.empty:
        return counts
    for column in FUNDAMENTAL_METRIC_COLUMNS:
        if column not in snapshot.columns:
            counts[column] = int(len(snapshot))
            continue
        counts[column] = int(snapshot[column].apply(_is_missing).sum())
    return counts


def _disabled_coverage_report(
    config: ScoringConfig,
    fundamental_config: FundamentalDataConfig,
    scores_df: pd.DataFrame,
    model_metadata: dict,
) -> dict:
    run_date = str(scores_df["run_date"].iloc[0]) if not scores_df.empty else str(model_metadata.get("run_date", ""))
    universe = str(scores_df["universe"].iloc[0]) if not scores_df.empty else config.universe
    universe_display_name = (
        str(scores_df["universe_display_name"].iloc[0])
        if not scores_df.empty
        else (config.universe_display_name or config.universe)
    )
    benchmark = str(scores_df["benchmark"].iloc[0]) if not scores_df.empty else config.benchmark
    return {
        "run_date": run_date,
        "universe": universe,
        "universe_display_name": universe_display_name,
        "benchmark": benchmark,
        "input_file": str(fundamental_config.input_file),
        "input_status": INPUT_STATUS_DISABLED,
        "ticker_count": 0,
        "available_count": 0,
        "partial_count": 0,
        "missing_count": 0,
        "coverage_rate": 0.0,
        "missing_tickers": [],
        "missing_field_counts": {column: 0 for column in FUNDAMENTAL_METRIC_COLUMNS},
        "data_sources": [],
        "limitations": list(READ_ONLY_LIMITATIONS),
    }


def _empty_snapshot_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=FUNDAMENTAL_SNAPSHOT_COLUMNS)


def _resolve_output_path(output_dir: Path, configured: str) -> Path:
    path = Path(configured)
    if path.is_absolute():
        return path
    if len(path.parts) == 1:
        return output_dir / path
    return path
