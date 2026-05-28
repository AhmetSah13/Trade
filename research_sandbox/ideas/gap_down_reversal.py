from __future__ import annotations

from typing import Any

import pandas as pd


DEFAULT_PARAMS = {
    "gap_threshold": -0.03,
    "volume_window": 20,
    "volume_mult": 1.0,
}


def generate_signals(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Gap-down reversal with prior-volume confirmation."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    gap_threshold = float(params["gap_threshold"])
    volume_window = int(params["volume_window"])
    volume_mult = float(params["volume_mult"])

    columns = ["ticker", "signal_date", "signal", "score", "reason"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    out = df.sort_values("date").copy()
    ticker = str(out["ticker"].iloc[0]).upper() if "ticker" in out.columns and not out.empty else ""
    previous_close = out["close"].shift(1)
    gap_return = out["open"] / previous_close.replace(0, pd.NA) - 1.0
    intraday_recovery = out["close"] / out["open"].replace(0, pd.NA) - 1.0

    if "volume" in out.columns:
        avg_volume = out["volume"].rolling(volume_window, min_periods=volume_window).mean().shift(1)
        volume_ratio = out["volume"] / avg_volume.replace(0, pd.NA)
        volume_ok = out["volume"] > volume_mult * avg_volume
    else:
        volume_ratio = pd.Series(pd.NA, index=out.index)
        volume_ok = pd.Series(False, index=out.index)

    signal = (
        (gap_return <= gap_threshold)
        & (intraday_recovery > 0)
        & (out["close"] > out["open"])
        & volume_ok
    )
    score = intraday_recovery.fillna(0.0) + gap_return.abs().fillna(0.0) + volume_ratio.fillna(0.0).clip(upper=10.0)

    signals = pd.DataFrame(
        {
            "ticker": ticker,
            "signal_date": out["date"],
            "signal": signal.fillna(False).astype(int),
            "score": score,
            "reason": "gap_down_reversal",
        }
    )
    return signals.loc[signals["signal"] == 1, columns].reset_index(drop=True)

