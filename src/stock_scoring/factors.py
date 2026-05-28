from __future__ import annotations

import math

import pandas as pd

from .config import ScoringConfig


def _momentum(close: pd.Series, window: int) -> float | None:
    if len(close) <= window:
        return None
    old = close.iloc[-window - 1]
    if old == 0 or pd.isna(old):
        return None
    return float(close.iloc[-1] / old - 1.0)


def _volatility(close: pd.Series, window: int) -> float | None:
    returns = close.pct_change().dropna()
    if len(returns) < window:
        return None
    value = float(returns.tail(window).std())
    return None if math.isnan(value) else value


def build_factor_row(
    ticker: str,
    ticker_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    config: ScoringConfig,
) -> dict:
    warnings: list[str] = []
    if ticker_df.empty:
        return _insufficient_row(ticker, ["DATA_MISSING"])

    clean = ticker_df.dropna(subset=["Close", "Volume"]).copy()
    if len(clean) < config.min_history_days:
        warnings.append("INSUFFICIENT_HISTORY")

    latest_date = pd.to_datetime(clean["Date"]).max() if not clean.empty else None
    benchmark_latest = pd.to_datetime(benchmark_df["Date"]).max() if not benchmark_df.empty else None
    if latest_date is not None and benchmark_latest is not None:
        stale_days = int((benchmark_latest - latest_date).days)
        if stale_days > config.stale_after_days:
            warnings.append("STALE_TICKER_DATA")

    if warnings:
        row = _insufficient_row(ticker, warnings)
        row["latest_date"] = latest_date.date().isoformat() if latest_date is not None else None
        return row

    close = clean["Close"].astype(float).reset_index(drop=True)
    volume = clean["Volume"].astype(float).reset_index(drop=True)
    bench_close = benchmark_df["Close"].astype(float).reset_index(drop=True)

    mom20 = _momentum(close, 20)
    mom60 = _momentum(close, 60)
    bench_mom20 = _momentum(bench_close, 20)
    bench_mom60 = _momentum(bench_close, 60)
    vol20 = _volatility(close, 20)
    avg_volume20 = float(volume.tail(20).mean()) if len(volume) >= 20 else None
    trend_ma = float(close.tail(config.trend_window).mean()) if len(close) >= config.trend_window else None
    distance_ma = float(close.iloc[-1] / trend_ma - 1.0) if trend_ma and trend_ma != 0 else None
    pullback5 = _momentum(close, 5)
    liquidity_ok = bool(close.iloc[-1] >= config.min_price and (avg_volume20 or 0.0) >= config.min_avg_volume)

    factor_values = {
        "momentum_20": mom20,
        "momentum_60": mom60,
        "benchmark_momentum_20": bench_mom20,
        "benchmark_momentum_60": bench_mom60,
        "relative_momentum_20": _diff(mom20, bench_mom20),
        "relative_momentum_60": _diff(mom60, bench_mom60),
        "volatility_20": vol20,
        "avg_volume_20": avg_volume20,
        "distance_trend_ma": distance_ma,
        "pullback_5": pullback5,
        "liquidity_ok": liquidity_ok,
    }
    missing = [name for name, value in factor_values.items() if value is None and name != "liquidity_ok"]
    warnings.extend([f"MISSING_{name.upper()}" for name in missing])
    return {
        "ticker": ticker,
        "latest_date": latest_date.date().isoformat() if latest_date is not None else None,
        "data_quality_status": "OK" if not warnings else "WARNING",
        "data_warnings": warnings,
        **factor_values,
    }


def build_factor_table(
    market_data: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    config: ScoringConfig,
) -> pd.DataFrame:
    rows = [build_factor_row(ticker, df, benchmark_df, config) for ticker, df in market_data.items()]
    return pd.DataFrame(rows)


def _diff(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(left - right)


def _insufficient_row(ticker: str, warnings: list[str]) -> dict:
    return {
        "ticker": ticker,
        "latest_date": None,
        "data_quality_status": "INSUFFICIENT_DATA",
        "data_warnings": warnings,
        "momentum_20": None,
        "momentum_60": None,
        "benchmark_momentum_20": None,
        "benchmark_momentum_60": None,
        "relative_momentum_20": None,
        "relative_momentum_60": None,
        "volatility_20": None,
        "avg_volume_20": None,
        "distance_trend_ma": None,
        "pullback_5": None,
        "liquidity_ok": False,
    }

