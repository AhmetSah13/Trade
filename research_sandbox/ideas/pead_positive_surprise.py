from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_PARAMS = {
    "surprise_threshold": 0.05,
    "require_positive_actual_eps": True,
}


def _load_earnings(params: dict[str, Any]) -> pd.DataFrame:
    earnings_df = params.get("earnings")
    if isinstance(earnings_df, pd.DataFrame):
        out = earnings_df.copy()
    else:
        earnings_file = params.get("earnings_file")
        if not earnings_file:
            raise ValueError("pead_positive_surprise requires earnings data (--earnings-file).")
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
    """PEAD v1: positive earnings surprise events only."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    threshold = float(params["surprise_threshold"])
    require_positive_actual_eps = bool(params["require_positive_actual_eps"])

    columns = ["ticker", "signal_date", "signal", "score", "reason", "surprise", "surprise_pct"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)

    ticker = str(df["ticker"].iloc[0]).upper()
    earnings = _load_earnings(params)
    earnings = earnings.copy()
    earnings["ticker"] = earnings["ticker"].astype(str).str.upper()
    earnings = earnings[earnings["ticker"] == ticker].copy()
    if earnings.empty:
        return pd.DataFrame(columns=columns)

    earnings["signal_date"] = pd.to_datetime(earnings["date"], errors="coerce")
    earnings["eps_actual"] = pd.to_numeric(earnings["eps_actual"], errors="coerce")
    earnings["eps_estimate"] = pd.to_numeric(earnings["eps_estimate"], errors="coerce")
    earnings = earnings.dropna(subset=["signal_date", "eps_actual", "eps_estimate"]).copy()
    if earnings.empty:
        return pd.DataFrame(columns=columns)

    nonzero_estimate = earnings["eps_estimate"].abs() > 0
    earnings = earnings[nonzero_estimate].copy()
    if earnings.empty:
        return pd.DataFrame(columns=columns)

    earnings["surprise"] = earnings["eps_actual"] - earnings["eps_estimate"]
    earnings["surprise_pct"] = earnings["surprise"] / earnings["eps_estimate"].abs()
    signal_mask = earnings["surprise_pct"] >= threshold
    if require_positive_actual_eps:
        signal_mask = signal_mask & (earnings["eps_actual"] > 0)
    signals = earnings.loc[signal_mask].copy()
    if signals.empty:
        return pd.DataFrame(columns=columns)

    out = pd.DataFrame(
        {
            "ticker": signals["ticker"],
            "signal_date": signals["signal_date"],
            "signal": 1,
            "score": signals["surprise_pct"],
            "reason": "pead_positive_surprise",
            "surprise": signals["surprise"],
            "surprise_pct": signals["surprise_pct"],
        }
    )
    return out[columns].sort_values("signal_date").reset_index(drop=True)
