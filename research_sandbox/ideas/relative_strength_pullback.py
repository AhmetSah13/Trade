from __future__ import annotations

from typing import Any

import pandas as pd


DEFAULT_PARAMS = {
    "momentum_window": 60,
    "pullback_window": 5,
    "pullback_threshold": -0.03,
    "trend_window": 100,
}


def generate_signals(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Strong-stock pullback idea without a benchmark dependency in v1."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    momentum_window = int(params["momentum_window"])
    pullback_window = int(params["pullback_window"])
    pullback_threshold = float(params["pullback_threshold"])
    trend_window = int(params["trend_window"])

    columns = ["ticker", "signal_date", "signal", "score", "reason"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    out = df.sort_values("date").copy()
    ticker = str(out["ticker"].iloc[0]).upper() if "ticker" in out.columns and not out.empty else ""
    stock_momentum = out["close"] / out["close"].shift(momentum_window).replace(0, pd.NA) - 1.0
    short_pullback = out["close"] / out["close"].shift(pullback_window).replace(0, pd.NA) - 1.0
    trend_ma = out["close"].rolling(trend_window, min_periods=trend_window).mean().shift(1)

    signal = (
        (stock_momentum > 0.10)
        & (short_pullback < pullback_threshold)
        & (out["close"] > trend_ma)
    )
    score = stock_momentum.fillna(0.0) + short_pullback.abs().fillna(0.0)

    signals = pd.DataFrame(
        {
            "ticker": ticker,
            "signal_date": out["date"],
            "signal": signal.fillna(False).astype(int),
            "score": score,
            "reason": "relative_strength_pullback",
        }
    )
    return signals.loc[signals["signal"] == 1, columns].reset_index(drop=True)

