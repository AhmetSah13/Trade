from __future__ import annotations

from typing import Any

import pandas as pd


DEFAULT_PARAMS = {
    "gap_threshold": 0.03,
    "volume_window": 20,
    "volume_mult": 1.5,
    "relative_strength_window": 20,
    "relative_strength_threshold": 0.03,
    "trend_window": 100,
}


def _benchmark_from_params(params: dict[str, Any]) -> pd.DataFrame:
    benchmark = params.get("benchmark")
    if benchmark is None:
        benchmark = params.get("benchmark_df")
    if benchmark is None or not isinstance(benchmark, pd.DataFrame) or benchmark.empty:
        raise ValueError(
            "benchmark_aware_gap_up_continuation requires benchmark data; pass --benchmark SPY or --benchmark QQQ"
        )
    required = {"date", "close"}
    if not required.issubset(benchmark.columns):
        raise ValueError("benchmark dataframe must include date and close columns")
    return benchmark


def generate_signals(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    params = {**DEFAULT_PARAMS, **(params or {})}
    benchmark = _benchmark_from_params(params)
    gap_threshold = float(params["gap_threshold"])
    volume_window = int(params["volume_window"])
    volume_mult = float(params["volume_mult"])
    rs_window = int(params["relative_strength_window"])
    rs_threshold = float(params["relative_strength_threshold"])
    trend_window = int(params["trend_window"])

    columns = ["ticker", "signal_date", "signal", "score", "reason"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    stock = df.sort_values("date").copy()
    stock["date"] = pd.to_datetime(stock["date"], errors="coerce")
    stock = stock.dropna(subset=["date"])
    stock["stock_open"] = pd.to_numeric(stock["open"], errors="coerce")
    stock["stock_close"] = pd.to_numeric(stock["close"], errors="coerce")
    stock["stock_volume"] = pd.to_numeric(stock.get("volume", pd.Series(dtype=float)), errors="coerce")
    ticker = str(stock["ticker"].iloc[0]).upper() if "ticker" in stock.columns and not stock.empty else ""

    bench = benchmark[["date", "close"]].copy()
    bench["date"] = pd.to_datetime(bench["date"], errors="coerce")
    bench["benchmark_close"] = pd.to_numeric(bench["close"], errors="coerce")
    bench = bench.dropna(subset=["date", "benchmark_close"]).sort_values("date")
    bench = bench[["date", "benchmark_close"]].drop_duplicates(subset=["date"], keep="last")

    out = stock.merge(bench, on="date", how="left").sort_values("date").reset_index(drop=True)
    if out["benchmark_close"].notna().sum() == 0:
        raise ValueError("benchmark_aware_gap_up_continuation could not align benchmark by date")

    previous_close = out["stock_close"].shift(1)
    gap_return = out["stock_open"] / previous_close.replace(0, pd.NA) - 1.0
    intraday_hold = out["stock_close"] / out["stock_open"].replace(0, pd.NA) - 1.0
    volume_ma = out["stock_volume"].rolling(volume_window, min_periods=volume_window).mean().shift(1)
    volume_ratio = out["stock_volume"] / volume_ma.replace(0, pd.NA)

    stock_momentum_20 = out["stock_close"] / out["stock_close"].shift(rs_window).replace(0, pd.NA) - 1.0
    benchmark_momentum_20 = (
        out["benchmark_close"] / out["benchmark_close"].shift(rs_window).replace(0, pd.NA) - 1.0
    )
    relative_strength_20 = stock_momentum_20 - benchmark_momentum_20

    trend_ma = out["stock_close"].rolling(trend_window, min_periods=trend_window).mean().shift(1)
    trend_filter = out["stock_close"] > trend_ma

    signal = (
        (gap_return > gap_threshold)
        & (intraday_hold > 0.0)
        & (volume_ratio > volume_mult)
        & (relative_strength_20 > rs_threshold)
        & trend_filter
    )
    score = gap_return.fillna(0.0) + relative_strength_20.fillna(0.0) + (0.1 * volume_ratio.fillna(0.0))

    signals = pd.DataFrame(
        {
            "ticker": ticker,
            "signal_date": out["date"],
            "signal": signal.fillna(False).astype(int),
            "score": score,
            "reason": "benchmark_aware_gap_up_continuation",
        }
    )
    return signals.loc[signals["signal"] == 1, columns].reset_index(drop=True)
