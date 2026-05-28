from __future__ import annotations

from typing import Any

import pandas as pd


DEFAULT_PARAMS = {
    "momentum_window": 60,
    "benchmark_window": 60,
    "relative_strength_threshold": 0.05,
    "stock_momentum_threshold": 0.10,
    "pullback_window": 5,
    "pullback_threshold": -0.03,
    "trend_window": 100,
}


def _benchmark_from_params(params: dict[str, Any]) -> pd.DataFrame:
    benchmark = params.get("benchmark")
    if benchmark is None:
        benchmark = params.get("benchmark_df")
    if benchmark is None or not isinstance(benchmark, pd.DataFrame) or benchmark.empty:
        raise ValueError("benchmark_relative_strength_pullback requires benchmark data; pass --benchmark SPY or --benchmark QQQ")
    required = {"date", "close"}
    if not required.issubset(benchmark.columns):
        raise ValueError("benchmark dataframe must include date and close columns")
    return benchmark


def generate_signals(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    params = {**DEFAULT_PARAMS, **(params or {})}
    benchmark = _benchmark_from_params(params)
    momentum_window = int(params["momentum_window"])
    benchmark_window = int(params["benchmark_window"])
    relative_strength_threshold = float(params["relative_strength_threshold"])
    stock_momentum_threshold = float(params["stock_momentum_threshold"])
    pullback_window = int(params["pullback_window"])
    pullback_threshold = float(params["pullback_threshold"])
    trend_window = int(params["trend_window"])

    columns = ["ticker", "signal_date", "signal", "score", "reason"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    stock = df.sort_values("date").copy()
    stock["date"] = pd.to_datetime(stock["date"], errors="coerce")
    stock["stock_close"] = pd.to_numeric(stock["close"], errors="coerce")
    ticker = str(stock["ticker"].iloc[0]).upper() if "ticker" in stock.columns and not stock.empty else ""

    bench = benchmark[["date", "close"]].copy()
    bench["date"] = pd.to_datetime(bench["date"], errors="coerce")
    bench["benchmark_close"] = pd.to_numeric(bench["close"], errors="coerce")
    bench = bench.dropna(subset=["date", "benchmark_close"]).sort_values("date")
    bench = bench[["date", "benchmark_close"]].drop_duplicates(subset=["date"], keep="last")

    out = stock.merge(bench, on="date", how="left").sort_values("date").reset_index(drop=True)
    stock_momentum = out["stock_close"] / out["stock_close"].shift(momentum_window).replace(0, pd.NA) - 1.0
    benchmark_momentum = out["benchmark_close"] / out["benchmark_close"].shift(benchmark_window).replace(0, pd.NA) - 1.0
    relative_strength = stock_momentum - benchmark_momentum
    short_pullback = out["stock_close"] / out["stock_close"].shift(pullback_window).replace(0, pd.NA) - 1.0
    trend_ma = out["stock_close"].rolling(trend_window, min_periods=trend_window).mean().shift(1)
    trend_filter = out["stock_close"] > trend_ma

    signal = (
        (relative_strength > relative_strength_threshold)
        & (stock_momentum > stock_momentum_threshold)
        & (short_pullback < pullback_threshold)
        & trend_filter
    )
    score = relative_strength.fillna(0.0) + short_pullback.abs().fillna(0.0)

    signals = pd.DataFrame(
        {
            "ticker": ticker,
            "signal_date": out["date"],
            "signal": signal.fillna(False).astype(int),
            "score": score,
            "reason": "benchmark_relative_strength_pullback",
        }
    )
    return signals.loc[signals["signal"] == 1, columns].reset_index(drop=True)
