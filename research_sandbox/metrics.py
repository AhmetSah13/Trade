from __future__ import annotations

from typing import Any

import pandas as pd


def equity_curve(returns: pd.Series) -> pd.Series:
    if returns.empty:
        return pd.Series([1.0])
    return (1.0 + returns.astype(float)).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    curve = equity_curve(returns)
    peaks = curve.cummax()
    drawdowns = curve / peaks - 1.0
    return float(drawdowns.min()) if not drawdowns.empty else 0.0


def summarize_trades(trades: pd.DataFrame, skipped_count: int = 0) -> dict[str, Any]:
    if trades is None or trades.empty:
        return {
            "trade_count": 0,
            "avg_return": None,
            "median_return": None,
            "win_rate": None,
            "profit_factor": None,
            "max_drawdown": 0.0,
            "exposure_days": 0,
            "skipped_count": int(skipped_count),
        }

    returns = pd.to_numeric(trades["net_return"], errors="coerce").dropna()
    winners = returns[returns > 0]
    losers = returns[returns < 0]
    gross_profit = float(winners.sum())
    gross_loss = float(abs(losers.sum()))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = None

    return {
        "trade_count": int(len(returns)),
        "avg_return": float(returns.mean()) if len(returns) else None,
        "median_return": float(returns.median()) if len(returns) else None,
        "win_rate": float((returns > 0).mean()) if len(returns) else None,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown(returns),
        "exposure_days": int(pd.to_numeric(trades.get("hold_days", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()),
        "skipped_count": int(skipped_count),
    }


def summarize_with_split(
    trades: pd.DataFrame,
    skipped_count: int = 0,
    train_fraction: float = 0.7,
) -> dict[str, Any]:
    summary = summarize_trades(trades, skipped_count=skipped_count)
    if trades is None or trades.empty:
        summary["train"] = summarize_trades(pd.DataFrame(), skipped_count=0)
        summary["test"] = summarize_trades(pd.DataFrame(), skipped_count=0)
        return summary

    ordered = trades.copy()
    ordered["signal_date"] = pd.to_datetime(ordered["signal_date"], errors="coerce")
    ordered = ordered.sort_values("signal_date").reset_index(drop=True)
    split_idx = int(len(ordered) * float(train_fraction))
    split_idx = max(0, min(len(ordered), split_idx))
    summary["train_fraction"] = float(train_fraction)
    summary["train"] = summarize_trades(ordered.iloc[:split_idx], skipped_count=0)
    summary["test"] = summarize_trades(ordered.iloc[split_idx:], skipped_count=0)
    return summary

