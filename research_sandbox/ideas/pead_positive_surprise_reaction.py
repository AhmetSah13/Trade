from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_PARAMS = {
    "surprise_threshold": 0.05,
    "volume_mult": 1.2,
    "min_event_return": 0.0,
    "min_event_gap": -0.03,
    "require_positive_actual_eps": True,
}


def _load_earnings(params: dict[str, Any]) -> pd.DataFrame:
    earnings_df = params.get("earnings")
    if isinstance(earnings_df, pd.DataFrame):
        out = earnings_df.copy()
    else:
        earnings_file = params.get("earnings_file")
        if not earnings_file:
            raise ValueError("pead_positive_surprise_reaction requires earnings data (--earnings-file).")
        path = Path(str(earnings_file))
        if not path.exists():
            raise ValueError(f"Earnings CSV not found: {path}")
        out = pd.read_csv(path)
    required = {"ticker", "date", "eps_actual", "eps_estimate"}
    missing = sorted(required.difference(out.columns))
    if missing:
        raise ValueError(f"Earnings CSV missing columns: {missing}")
    return out


def generate_signals(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """PEAD v2: positive EPS surprise with event-day reaction confirmation."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    surprise_threshold = float(params["surprise_threshold"])
    volume_mult = float(params["volume_mult"])
    min_event_return = float(params["min_event_return"])
    min_event_gap = float(params["min_event_gap"])
    require_positive_actual_eps = bool(params["require_positive_actual_eps"])

    columns = [
        "ticker",
        "signal_date",
        "signal",
        "score",
        "reason",
        "surprise",
        "surprise_pct",
        "event_return",
        "event_gap",
        "volume_ratio",
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    ohlcv = df.sort_values("date").copy()
    ohlcv["date"] = pd.to_datetime(ohlcv["date"], errors="coerce")
    ohlcv = ohlcv.dropna(subset=["date"]).copy()
    if ohlcv.empty:
        return pd.DataFrame(columns=columns)
    ticker = str(ohlcv["ticker"].iloc[0]).upper()

    previous_close = ohlcv["close"].shift(1)
    event_return = ohlcv["close"] / ohlcv["open"].replace(0, pd.NA) - 1.0
    event_gap = ohlcv["open"] / previous_close.replace(0, pd.NA) - 1.0
    rolling_volume = ohlcv["volume"].rolling(20, min_periods=20).mean().shift(1)
    volume_ratio = ohlcv["volume"] / rolling_volume.replace(0, pd.NA)
    reaction = pd.DataFrame(
        {
            "signal_date": ohlcv["date"],
            "event_return": pd.to_numeric(event_return, errors="coerce"),
            "event_gap": pd.to_numeric(event_gap, errors="coerce"),
            "volume_ratio": pd.to_numeric(volume_ratio, errors="coerce"),
        }
    )

    earnings = _load_earnings(params)
    earnings["ticker"] = earnings["ticker"].astype(str).str.upper()
    earnings = earnings[earnings["ticker"] == ticker].copy()
    if earnings.empty:
        return pd.DataFrame(columns=columns)
    earnings["signal_date"] = pd.to_datetime(earnings["date"], errors="coerce")
    earnings["eps_actual"] = pd.to_numeric(earnings["eps_actual"], errors="coerce")
    earnings["eps_estimate"] = pd.to_numeric(earnings["eps_estimate"], errors="coerce")
    earnings = earnings.dropna(subset=["signal_date", "eps_actual", "eps_estimate"]).copy()
    earnings = earnings[earnings["eps_estimate"].abs() > 0].copy()
    if earnings.empty:
        return pd.DataFrame(columns=columns)

    earnings["surprise"] = earnings["eps_actual"] - earnings["eps_estimate"]
    earnings["surprise_pct"] = earnings["surprise"] / earnings["eps_estimate"].abs()
    merged = earnings.merge(reaction, on="signal_date", how="left")
    merged = merged.dropna(subset=["event_return", "event_gap", "volume_ratio"]).copy()
    if merged.empty:
        return pd.DataFrame(columns=columns)

    signal_mask = merged["surprise_pct"] >= surprise_threshold
    if require_positive_actual_eps:
        signal_mask = signal_mask & (merged["eps_actual"] > 0)
    signal_mask = (
        signal_mask
        & (merged["event_return"] > min_event_return)
        & (merged["volume_ratio"] > volume_mult)
        & (merged["event_gap"] > min_event_gap)
    )
    signals = merged.loc[signal_mask].copy()
    if signals.empty:
        return pd.DataFrame(columns=columns)

    signals["score"] = (
        signals["surprise_pct"].fillna(0.0)
        + signals["event_return"].fillna(0.0)
        + (0.1 * signals["volume_ratio"].fillna(0.0))
    )
    out = pd.DataFrame(
        {
            "ticker": signals["ticker"],
            "signal_date": signals["signal_date"],
            "signal": 1,
            "score": signals["score"],
            "reason": "pead_positive_surprise_reaction",
            "surprise": signals["surprise"],
            "surprise_pct": signals["surprise_pct"],
            "event_return": signals["event_return"],
            "event_gap": signals["event_gap"],
            "volume_ratio": signals["volume_ratio"],
        }
    )
    return out[columns].sort_values("signal_date").reset_index(drop=True)
