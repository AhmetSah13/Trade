from __future__ import annotations

from typing import Any

import pandas as pd


DEFAULT_PARAMS = {
    "lookback": 20,
    "volume_window": 20,
    "volume_mult": 1.5,
}


def generate_signals(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """20-day breakout with volume confirmation, using only prior bars for thresholds."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    lookback = int(params["lookback"])
    volume_window = int(params["volume_window"])
    volume_mult = float(params["volume_mult"])

    columns = ["ticker", "signal_date", "signal", "score", "reason"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    out = df.sort_values("date").copy()
    ticker = str(out["ticker"].iloc[0]).upper() if "ticker" in out.columns and not out.empty else ""

    prior_high = out["high"].rolling(lookback, min_periods=lookback).max().shift(1)
    if "volume" in out.columns:
        avg_volume = out["volume"].rolling(volume_window, min_periods=volume_window).mean().shift(1)
        volume_ratio = out["volume"] / avg_volume.replace(0, pd.NA)
        volume_ok = out["volume"] > volume_mult * avg_volume
    else:
        avg_volume = pd.Series(pd.NA, index=out.index)
        volume_ratio = pd.Series(pd.NA, index=out.index)
        volume_ok = pd.Series(False, index=out.index)

    breakout_strength = out["close"] / prior_high.replace(0, pd.NA) - 1.0
    signal = (out["close"] > prior_high) & volume_ok
    score = breakout_strength.fillna(0.0) + volume_ratio.fillna(0.0).clip(upper=10.0)

    signals = pd.DataFrame(
        {
            "ticker": ticker,
            "signal_date": out["date"],
            "signal": signal.fillna(False).astype(int),
            "score": score,
            "reason": "20d_breakout_volume_confirmed",
        }
    )
    return signals.loc[signals["signal"] == 1, columns].reset_index(drop=True)

