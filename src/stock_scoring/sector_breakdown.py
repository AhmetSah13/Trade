from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

SECTOR_BREAKDOWN_COLUMNS = [
    "run_date",
    "universe",
    "universe_display_name",
    "benchmark",
    "sector",
    "ticker_count",
    "scored_ticker_count",
    "candidate_count",
    "watchlist_count",
    "avoid_count",
    "insufficient_data_count",
    "average_final_score",
    "median_final_score",
    "average_relative_momentum_score",
    "average_trend_quality_score",
    "average_risk_volatility_score",
    "average_liquidity_score",
    "warning_count_total",
    "data_quality_warning_count",
    "top_tickers_by_score",
]

LABEL_COLUMNS = {
    "Candidate": "candidate_count",
    "Watchlist": "watchlist_count",
    "Avoid": "avoid_count",
    "Insufficient Data": "insufficient_data_count",
}

UNKNOWN_SECTOR = "Unknown"
DEFAULT_TOP_TICKER_COUNT = 3


def load_ticker_sector_map(path: str | Path) -> dict[str, str]:
    """Load ticker -> sector mapping from ticker_categories.csv (category column)."""
    csv_path = Path(path)
    if not csv_path.exists():
        return {}

    mapping: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return mapping
        ticker_key = _resolve_column(reader.fieldnames, ("ticker", "symbol"))
        sector_key = _resolve_column(reader.fieldnames, ("sector", "category"))
        if ticker_key is None:
            return mapping
        for row in reader:
            raw_ticker = (row.get(ticker_key) or "").strip()
            if not raw_ticker or raw_ticker.startswith("#"):
                continue
            ticker = raw_ticker.upper()
            if sector_key is None:
                mapping[ticker] = UNKNOWN_SECTOR
                continue
            raw_sector = (row.get(sector_key) or "").strip()
            mapping[ticker] = _normalize_sector_name(raw_sector)
    return mapping


def build_sector_breakdown(
    scores_df: pd.DataFrame,
    sector_map: dict[str, str],
    *,
    top_ticker_count: int = DEFAULT_TOP_TICKER_COUNT,
) -> pd.DataFrame:
    if scores_df.empty:
        return pd.DataFrame(columns=SECTOR_BREAKDOWN_COLUMNS)

    working = scores_df.copy()
    working["sector"] = working["ticker"].astype(str).str.upper().map(lambda ticker: sector_map.get(ticker, UNKNOWN_SECTOR))

    run_date = _first_non_null(working, "run_date")
    universe = _first_non_null(working, "universe")
    universe_display_name = _first_non_null(working, "universe_display_name")
    benchmark = _first_non_null(working, "benchmark")

    rows: list[dict] = []
    for sector, group in working.groupby("sector", sort=False):
        scored = group[group["final_score"].notna()].copy()
        rows.append(
            {
                "run_date": run_date,
                "universe": universe,
                "universe_display_name": universe_display_name,
                "benchmark": benchmark,
                "sector": sector,
                "ticker_count": int(len(group)),
                "scored_ticker_count": int(len(scored)),
                "candidate_count": _label_count(group, "Candidate"),
                "watchlist_count": _label_count(group, "Watchlist"),
                "avoid_count": _label_count(group, "Avoid"),
                "insufficient_data_count": _label_count(group, "Insufficient Data"),
                "average_final_score": _mean(scored["final_score"]),
                "median_final_score": _median(scored["final_score"]),
                "average_relative_momentum_score": _mean(scored["relative_momentum_score"]),
                "average_trend_quality_score": _mean(scored["trend_quality_score"]),
                "average_risk_volatility_score": _mean(scored["risk_volatility_score"]),
                "average_liquidity_score": _mean(scored["liquidity_score"]),
                "warning_count_total": int(pd.to_numeric(group["warning_count"], errors="coerce").fillna(0).sum()),
                "data_quality_warning_count": _data_quality_warning_count(group),
                "top_tickers_by_score": _format_top_tickers(scored, top_ticker_count),
            }
        )

    out = pd.DataFrame(rows, columns=SECTOR_BREAKDOWN_COLUMNS)
    return _sort_sectors(out)


def write_sector_breakdown(path: Path, breakdown: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    breakdown.to_csv(path, index=False)
    return path


def _resolve_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {name.strip().lower(): name for name in fieldnames}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def _normalize_sector_name(raw_sector: str) -> str:
    if not raw_sector or raw_sector.startswith("#"):
        return UNKNOWN_SECTOR
    cleaned = raw_sector.replace("_", " ").strip()
    if not cleaned:
        return UNKNOWN_SECTOR
    return " ".join(part.capitalize() for part in cleaned.split())


def _label_count(group: pd.DataFrame, label: str) -> int:
    if "label" not in group.columns:
        return 0
    return int((group["label"].astype(str) == label).sum())


def _data_quality_warning_count(group: pd.DataFrame) -> int:
    if group.empty:
        return 0
    status_warn = (
        group["data_quality_status"].astype(str).str.upper() != "OK"
        if "data_quality_status" in group.columns
        else pd.Series(False, index=group.index)
    )
    warning_flag = pd.to_numeric(group.get("warning_count", 0), errors="coerce").fillna(0) > 0
    return int((status_warn | warning_flag).sum())


def _format_top_tickers(scored: pd.DataFrame, top_n: int) -> str:
    if scored.empty or top_n <= 0:
        return ""
    ordered = scored.copy()
    ordered["final_score"] = pd.to_numeric(ordered["final_score"], errors="coerce")
    ordered = ordered.dropna(subset=["final_score"])
    ordered = ordered.sort_values(["final_score", "ticker"], ascending=[False, True]).head(top_n)
    parts = [f"{row['ticker']} ({float(row['final_score']):.2f})" for _, row in ordered.iterrows()]
    return "; ".join(parts)


def _mean(series: pd.Series) -> float | None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return None
    return round(float(numeric.mean()), 6)


def _median(series: pd.Series) -> float | None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return None
    return round(float(numeric.median()), 6)


def _first_non_null(df: pd.DataFrame, column: str) -> str | None:
    if column not in df.columns:
        return None
    values = df[column].dropna()
    if values.empty:
        return None
    return str(values.iloc[0])


def _sort_sectors(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["_sort_key"] = out["sector"].map(lambda sector: (sector == UNKNOWN_SECTOR, str(sector).lower()))
    out = out.sort_values("_sort_key").drop(columns="_sort_key").reset_index(drop=True)
    return out[SECTOR_BREAKDOWN_COLUMNS]
