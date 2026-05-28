from __future__ import annotations

from typing import Any

import pandas as pd


NO_FUTURE_BAR = "NO_FUTURE_BAR"


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "ticker",
            "signal_date",
            "entry_date",
            "exit_date",
            "entry_price",
            "exit_price",
            "hold_days",
            "gross_return",
            "net_return",
            "cost_bps",
            "score",
            "reason",
        ]
    )


def _empty_skipped() -> pd.DataFrame:
    return pd.DataFrame(columns=["ticker", "signal_date", "skip_reason", "score", "reason"])


def backtest_signals(
    ohlcv: pd.DataFrame,
    signals: pd.DataFrame,
    hold_days: int = 5,
    cost_bps: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest close-generated signals with next-open entries and fixed holding exits."""
    if ohlcv is None or ohlcv.empty or signals is None or signals.empty:
        return _empty_trades(), _empty_skipped()

    hold_days = int(hold_days)
    cost_rate = float(cost_bps) / 10_000.0
    trades: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    data = ohlcv.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    sigs = signals.copy()
    sigs["signal_date"] = pd.to_datetime(sigs["signal_date"], errors="coerce")
    sigs = sigs[sigs.get("signal", 1).astype(int) == 1].sort_values(["ticker", "signal_date"])

    grouped = {str(t).upper(): g.sort_values("date").reset_index(drop=True) for t, g in data.groupby("ticker")}

    for _, signal in sigs.iterrows():
        ticker = str(signal.get("ticker", "")).upper()
        signal_date = pd.Timestamp(signal.get("signal_date"))
        ticker_df = grouped.get(ticker)
        skip_base = {
            "ticker": ticker,
            "signal_date": signal_date.date().isoformat() if not pd.isna(signal_date) else "",
            "skip_reason": NO_FUTURE_BAR,
            "score": signal.get("score"),
            "reason": signal.get("reason"),
        }
        if ticker_df is None or ticker_df.empty or pd.isna(signal_date):
            skipped.append(skip_base)
            continue

        future = ticker_df[ticker_df["date"] > signal_date].reset_index(drop=True)
        if len(future) < max(1, hold_days):
            skipped.append(skip_base)
            continue

        entry_row = future.iloc[0]
        exit_idx = hold_days - 1
        if exit_idx >= len(future):
            skipped.append(skip_base)
            continue
        exit_row = future.iloc[exit_idx]

        entry_price = float(entry_row["open"])
        exit_price = float(exit_row["close"])
        if entry_price <= 0 or pd.isna(entry_price) or pd.isna(exit_price):
            skipped.append(skip_base)
            continue

        gross_return = exit_price / entry_price - 1.0
        net_return = gross_return - (2.0 * cost_rate)
        trades.append(
            {
                "ticker": ticker,
                "signal_date": signal_date.date().isoformat(),
                "entry_date": pd.Timestamp(entry_row["date"]).date().isoformat(),
                "exit_date": pd.Timestamp(exit_row["date"]).date().isoformat(),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "hold_days": hold_days,
                "gross_return": gross_return,
                "net_return": net_return,
                "cost_bps": float(cost_bps),
                "score": signal.get("score"),
                "reason": signal.get("reason"),
            }
        )

    return pd.DataFrame(trades, columns=_empty_trades().columns), pd.DataFrame(skipped, columns=_empty_skipped().columns)

