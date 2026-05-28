from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def load_ohlcv_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    df = pd.read_csv(path)
    rename = {col: col.strip().title() for col in df.columns}
    rename.update({"date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    df = df.rename(columns=rename)
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    df = df[REQUIRED_COLUMNS].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=["Date"]).drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)


def load_market_data(tickers: list[str], data_dir: Path) -> dict[str, pd.DataFrame]:
    return {ticker: load_ohlcv_csv(data_dir / f"{ticker}.csv") for ticker in tickers}


def load_benchmark_data(benchmark: str, benchmark_dir: Path) -> pd.DataFrame:
    return load_ohlcv_csv(benchmark_dir / f"{benchmark.upper()}.csv")

