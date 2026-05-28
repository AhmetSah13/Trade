from __future__ import annotations

import math

import pandas as pd


FLAG_DESCRIPTIONS = {
    "BENCHMARK_CONTEXT_NORMAL": "Benchmark momentum and volatility do not trigger any caution flag in this read-only context model.",
    "BENCHMARK_20D_MOMENTUM_NEGATIVE": "Benchmark 20-day momentum is below zero.",
    "BENCHMARK_60D_MOMENTUM_NEGATIVE": "Benchmark 60-day momentum is below zero.",
    "BENCHMARK_VOLATILITY_ELEVATED": "Benchmark 20-day realized volatility is elevated relative to the MVP threshold.",
    "BENCHMARK_DATA_MISSING": "Benchmark OHLCV data is missing or incomplete.",
}


def _momentum(close: pd.Series, window: int) -> float | None:
    if len(close) <= window:
        return None
    old = close.iloc[-window - 1]
    if old == 0 or pd.isna(old):
        return None
    return float(close.iloc[-1] / old - 1.0)


def _realized_volatility(close: pd.Series, window: int) -> float | None:
    returns = close.pct_change().dropna()
    if len(returns) < window:
        return None
    value = float(returns.tail(window).std())
    return None if math.isnan(value) else value


def build_benchmark_context(benchmark: str, benchmark_df: pd.DataFrame, stale_after_days: int = 3) -> dict:
    if benchmark_df.empty or "Close" not in benchmark_df:
        return {
            "benchmark": benchmark,
            "latest_date": None,
            "momentum_20": None,
            "momentum_60": None,
            "realized_volatility_20": None,
            "context_flags": ["BENCHMARK_DATA_MISSING"],
            "context_flag_descriptions": {"BENCHMARK_DATA_MISSING": FLAG_DESCRIPTIONS["BENCHMARK_DATA_MISSING"]},
            "data_freshness_status": "MISSING",
        }

    latest_date = pd.to_datetime(benchmark_df["Date"]).max()
    close = benchmark_df["Close"].astype(float)
    momentum_20 = _momentum(close, 20)
    momentum_60 = _momentum(close, 60)
    vol_20 = _realized_volatility(close, 20)
    flags: list[str] = []
    if momentum_20 is not None and momentum_20 < 0:
        flags.append("BENCHMARK_20D_MOMENTUM_NEGATIVE")
    if momentum_60 is not None and momentum_60 < 0:
        flags.append("BENCHMARK_60D_MOMENTUM_NEGATIVE")
    if vol_20 is not None and vol_20 > 0.03:
        flags.append("BENCHMARK_VOLATILITY_ELEVATED")
    if not flags:
        flags.append("BENCHMARK_CONTEXT_NORMAL")

    return {
        "benchmark": benchmark,
        "latest_date": latest_date.date().isoformat(),
        "momentum_20": momentum_20,
        "momentum_60": momentum_60,
        "realized_volatility_20": vol_20,
        "context_flags": flags,
        "context_flag_descriptions": {flag: FLAG_DESCRIPTIONS.get(flag, flag) for flag in flags},
        "data_freshness_status": "FRESH",
    }
