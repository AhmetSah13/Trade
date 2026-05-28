from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_COLUMNS = ["date", "open", "high", "low", "close"]


def _canonical_columns(columns: Iterable[str]) -> dict[str, str]:
    normalized = {str(col).strip().lower(): str(col) for col in columns}
    mapping: dict[str, str] = {}

    aliases = {
        "date": ["date"],
        "open": ["open"],
        "high": ["high"],
        "low": ["low"],
        "close": ["close", "adj close", "adj_close", "adjusted close"],
        "volume": ["volume"],
        "ticker": ["ticker", "symbol"],
    }

    for target, names in aliases.items():
        for name in names:
            if name in normalized:
                mapping[normalized[name]] = target
                break
    return mapping


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load one OHLCV CSV and normalize the minimal research schema."""
    csv_path = Path(path)
    df = pd.read_csv(csv_path)
    if df.empty:
        return pd.DataFrame(columns=["ticker", *REQUIRED_COLUMNS, "volume"])

    df = df.rename(columns=_canonical_columns(df.columns))
    if "ticker" not in df.columns:
        df["ticker"] = csv_path.stem.upper()
    else:
        df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()

    keep = ["ticker", *REQUIRED_COLUMNS]
    if "volume" in df.columns:
        keep.append("volume")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        return pd.DataFrame(columns=keep)

    out = df.loc[:, keep].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for col in ["open", "high", "low", "close"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "volume" in out.columns:
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce")

    out = out.dropna(subset=REQUIRED_COLUMNS)
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    return out


def load_data_dir(data_dir: str | Path, max_tickers: int | None = None) -> pd.DataFrame:
    """Load all CSV files in a directory into one normalized DataFrame."""
    root = Path(data_dir)
    paths = sorted(p for p in root.glob("*.csv") if p.is_file())
    if max_tickers is not None:
        paths = paths[: int(max_tickers)]

    frames = [load_ohlcv_csv(path) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=["ticker", *REQUIRED_COLUMNS, "volume"])
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)

