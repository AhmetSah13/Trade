from __future__ import annotations

from pathlib import Path

import pandas as pd

CANONICAL_SECTORS = frozenset(
    {
        "Technology",
        "Semiconductors",
        "Communication Services",
        "Consumer Discretionary",
        "Consumer Staples",
        "Financials",
        "Healthcare",
        "Industrials",
        "Energy",
        "Utilities",
        "Real Estate",
        "Materials",
        "ETF",
        "Unknown",
    }
)

LEGACY_SECTOR_ALIASES: dict[str, str] = {
    "tech": "Technology",
    "technology": "Technology",
    "semiconductors": "Semiconductors",
    "semis": "Semiconductors",
    "finance": "Financials",
    "financials": "Financials",
    "healthcare": "Healthcare",
    "health": "Healthcare",
    "consumer": "Consumer Discretionary",
    "consumer discretionary": "Consumer Discretionary",
    "consumer staples": "Consumer Staples",
    "communication services": "Communication Services",
    "communications": "Communication Services",
    "industrials": "Industrials",
    "energy": "Energy",
    "utilities": "Utilities",
    "real estate": "Real Estate",
    "materials": "Materials",
    "etf": "ETF",
    "unknown": "Unknown",
}

# Pre-expansion static mappings committed before sector-mapping-v1.
LEGACY_BASELINE_MAP: dict[str, str] = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "GOOG": "Technology",
    "AMZN": "Technology",
    "META": "Technology",
    "NFLX": "Technology",
    "ADBE": "Technology",
    "ORCL": "Technology",
    "CRM": "Technology",
    "INTU": "Technology",
    "NVDA": "Semiconductors",
    "AVGO": "Semiconductors",
    "AMD": "Semiconductors",
    "TSM": "Semiconductors",
    "ASML": "Semiconductors",
    "TXN": "Semiconductors",
    "LRCX": "Semiconductors",
    "JPM": "Financials",
    "BAC": "Financials",
    "WFC": "Financials",
    "C": "Financials",
    "GS": "Financials",
    "MS": "Financials",
    "BLK": "Financials",
    "V": "Financials",
    "MA": "Financials",
    "JNJ": "Healthcare",
    "PFE": "Healthcare",
    "UNH": "Healthcare",
    "MRK": "Healthcare",
    "ABBV": "Healthcare",
    "LLY": "Healthcare",
    "PG": "Consumer Staples",
    "KO": "Consumer Staples",
    "PEP": "Consumer Staples",
    "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary",
    "COST": "Consumer Staples",
    "HD": "Consumer Discretionary",
    "WMT": "Consumer Staples",
    "SPY": "ETF",
    "QQQ": "ETF",
    "XLK": "ETF",
    "XLF": "ETF",
    "XLV": "ETF",
    "XLY": "ETF",
}


def normalize_sector_label(sector: object) -> str:
    if sector is None:
        return "Unknown"
    raw = str(sector).strip()
    if not raw or raw.startswith("#"):
        return "Unknown"
    lowered = raw.lower()
    if lowered in LEGACY_SECTOR_ALIASES:
        return LEGACY_SECTOR_ALIASES[lowered]
    if raw in CANONICAL_SECTORS:
        return raw
    return raw


def is_unknown_sector(sector: object) -> bool:
    return normalize_sector_label(sector) == "Unknown"


def load_ticker_categories(categories_path: Path) -> pd.DataFrame:
    if not categories_path.exists():
        return pd.DataFrame(columns=["ticker", "category"])
    frame = pd.read_csv(categories_path)
    if "ticker" not in frame.columns:
        return pd.DataFrame(columns=["ticker", "category"])
    sector_col = "sector" if "sector" in frame.columns else "category"
    if sector_col not in frame.columns:
        frame["category"] = "Unknown"
        sector_col = "category"
    cleaned = frame.copy()
    cleaned["ticker"] = cleaned["ticker"].astype(str).str.strip().str.upper()
    cleaned = cleaned[
        cleaned["ticker"].ne("")
        & ~cleaned["ticker"].str.startswith("#")
    ]
    cleaned["category"] = cleaned[sector_col].map(normalize_sector_label)
    cleaned = cleaned.drop_duplicates(subset=["ticker"], keep="last")
    return cleaned.reset_index(drop=True)


def load_sector_map(categories_path: Path) -> dict[str, str]:
    frame = load_ticker_categories(categories_path)
    if frame.empty:
        return {}
    return {
        str(row["ticker"]).upper(): str(row["category"])
        for _, row in frame.iterrows()
        if str(row["ticker"]).strip()
    }


def validate_no_duplicate_tickers(frame: pd.DataFrame) -> list[str]:
    if frame.empty or "ticker" not in frame.columns:
        return []
    counts = frame["ticker"].astype(str).str.upper().value_counts()
    return sorted([ticker for ticker, count in counts.items() if count > 1])


def coverage_stats(
    universe_tickers: list[str],
    sector_map: dict[str, str],
) -> dict[str, object]:
    normalized = [str(ticker).strip().upper() for ticker in universe_tickers if str(ticker).strip()]
    mapped = [ticker for ticker in normalized if not is_unknown_sector(sector_map.get(ticker))]
    unknown = [ticker for ticker in normalized if is_unknown_sector(sector_map.get(ticker))]
    count = len(normalized)
    coverage = len(mapped) / count if count else 0.0
    sector_counts: dict[str, int] = {}
    for ticker in normalized:
        sector = normalize_sector_label(sector_map.get(ticker, "Unknown"))
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
    return {
        "ticker_count": count,
        "mapped_ticker_count": len(mapped),
        "unknown_ticker_count": len(unknown),
        "coverage_rate": round(coverage, 4),
        "unknown_sector_share": round(len(unknown) / count, 4) if count else 0.0,
        "unknown_tickers": sorted(unknown),
        "sector_counts": sector_counts,
    }


def load_universe_tickers(universe_file: Path) -> list[str]:
    if not universe_file.exists():
        return []
    return [
        line.strip().upper()
        for line in universe_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def baseline_sector_map_for_universe(universe_tickers: list[str]) -> dict[str, str]:
    return {
        ticker: LEGACY_BASELINE_MAP[ticker]
        for ticker in universe_tickers
        if ticker in LEGACY_BASELINE_MAP
    }
