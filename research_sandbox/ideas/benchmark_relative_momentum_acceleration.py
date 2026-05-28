from __future__ import annotations

from typing import Any

import pandas as pd


DEFAULT_PARAMS = {
    "relative_strength_threshold": 0.05,
    "stock_momentum_threshold": 0.15,
    "momentum_20_threshold": 0.05,
    "momentum_10_threshold": 0.02,
    "volume_mult": 1.2,
    "trend_window": 100,
}


def _benchmark_from_params(params: dict[str, Any]) -> pd.DataFrame:
    benchmark = params.get("benchmark")
    if benchmark is None:
        benchmark = params.get("benchmark_df")
    if benchmark is None or not isinstance(benchmark, pd.DataFrame) or benchmark.empty:
        raise ValueError("benchmark_relative_momentum_acceleration requires benchmark data; pass --benchmark SPY or --benchmark QQQ")
    required = {"date", "close"}
    if not required.issubset(benchmark.columns):
        raise ValueError("benchmark dataframe must include date and close columns")
    return benchmark


def generate_signals(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    params = {**DEFAULT_PARAMS, **(params or {})}
    benchmark = _benchmark_from_params(params)
    relative_strength_threshold = float(params["relative_strength_threshold"])
    stock_momentum_threshold = float(params["stock_momentum_threshold"])
    momentum_20_threshold = float(params["momentum_20_threshold"])
    momentum_10_threshold = float(params["momentum_10_threshold"])
    volume_mult = float(params["volume_mult"])
    trend_window = int(params["trend_window"])

    columns = ["ticker", "signal_date", "signal", "score", "reason"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    stock = df.sort_values("date").copy()
    stock["date"] = pd.to_datetime(stock["date"], errors="coerce")
    stock["stock_close"] = pd.to_numeric(stock["close"], errors="coerce")
    stock["stock_volume"] = pd.to_numeric(stock.get("volume", pd.Series(dtype=float)), errors="coerce")
    ticker = str(stock["ticker"].iloc[0]).upper() if "ticker" in stock.columns and not stock.empty else ""

    bench = benchmark[["date", "close"]].copy()
    bench["date"] = pd.to_datetime(bench["date"], errors="coerce")
    bench["benchmark_close"] = pd.to_numeric(bench["close"], errors="coerce")
    bench = bench.dropna(subset=["date", "benchmark_close"]).sort_values("date")
    bench = bench[["date", "benchmark_close"]].drop_duplicates(subset=["date"], keep="last")

    out = stock.merge(bench, on="date", how="left").sort_values("date").reset_index(drop=True)
    stock_momentum_60 = out["stock_close"] / out["stock_close"].shift(60).replace(0, pd.NA) - 1.0
    benchmark_momentum_60 = out["benchmark_close"] / out["benchmark_close"].shift(60).replace(0, pd.NA) - 1.0
    relative_strength_60 = stock_momentum_60 - benchmark_momentum_60
    momentum_20 = out["stock_close"] / out["stock_close"].shift(20).replace(0, pd.NA) - 1.0
    momentum_10 = out["stock_close"] / out["stock_close"].shift(10).replace(0, pd.NA) - 1.0
    acceleration = momentum_10 - momentum_20
    avg_volume = out["stock_volume"].rolling(20, min_periods=20).mean().shift(1)
    volume_ratio = out["stock_volume"] / avg_volume.replace(0, pd.NA)
    trend_ma = out["stock_close"].rolling(trend_window, min_periods=trend_window).mean().shift(1)
    trend_filter = out["stock_close"] > trend_ma

    signal = (
        (relative_strength_60 > relative_strength_threshold)
        & (stock_momentum_60 > stock_momentum_threshold)
        & (momentum_20 > momentum_20_threshold)
        & (momentum_10 > momentum_10_threshold)
        & (acceleration > 0)
        & (volume_ratio > volume_mult)
        & trend_filter
    )
    score = relative_strength_60.fillna(0.0) + momentum_20.fillna(0.0) + (0.5 * volume_ratio.fillna(0.0))

    signals = pd.DataFrame(
        {
            "ticker": ticker,
            "signal_date": out["date"],
            "signal": signal.fillna(False).astype(int),
            "score": score,
            "reason": "benchmark_relative_momentum_acceleration",
        }
    )
    return signals.loc[signals["signal"] == 1, columns].reset_index(drop=True)
