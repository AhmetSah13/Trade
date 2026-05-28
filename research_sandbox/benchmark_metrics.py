from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _max_drawdown(equity: pd.Series) -> float | None:
    values = pd.to_numeric(equity, errors="coerce").dropna()
    if values.empty:
        return None
    peak = values.cummax()
    drawdown = values / peak - 1.0
    return float(drawdown.min())


def _cagr(start_value: float, end_value: float, start_date: pd.Timestamp, end_date: pd.Timestamp) -> float | None:
    years = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days / 365.25
    if years <= 0 or start_value <= 0 or end_value <= 0:
        return None
    return float((end_value / start_value) ** (1.0 / years) - 1.0)


def _annualized_volatility(returns: pd.Series) -> float | None:
    returns = pd.to_numeric(returns, errors="coerce").dropna()
    if len(returns) <= 1:
        return None
    return float(returns.std(ddof=0) * math.sqrt(252))


def _sharpe(returns: pd.Series) -> float | None:
    returns = pd.to_numeric(returns, errors="coerce").dropna()
    if len(returns) <= 1:
        return None
    std = returns.std(ddof=0)
    if std <= 0:
        return None
    return float((returns.mean() / std) * math.sqrt(252))


def compute_benchmark_relative_metrics(
    portfolio_equity: pd.DataFrame,
    benchmark_ohlcv: pd.DataFrame,
    benchmark_name: str = "SPY",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute benchmark-relative metrics using exact date matches only.

    Benchmark prices are not forward-filled. Any portfolio equity date without a
    matching benchmark close is excluded from the aligned return series and
    counted in the returned metadata.
    """
    required_portfolio_cols = {"date", "equity"}
    required_benchmark_cols = {"date", "close"}
    if not required_portfolio_cols.issubset(portfolio_equity.columns):
        raise ValueError("portfolio_equity must include date and equity columns")
    if not required_benchmark_cols.issubset(benchmark_ohlcv.columns):
        raise ValueError("benchmark_ohlcv must include date and close columns")

    portfolio = portfolio_equity[["date", "equity"]].copy()
    portfolio["date"] = pd.to_datetime(portfolio["date"], errors="coerce")
    portfolio["equity"] = pd.to_numeric(portfolio["equity"], errors="coerce")
    portfolio = portfolio.dropna(subset=["date", "equity"]).sort_values("date")

    benchmark = benchmark_ohlcv[["date", "close"]].copy()
    benchmark["date"] = pd.to_datetime(benchmark["date"], errors="coerce")
    benchmark["benchmark_close"] = pd.to_numeric(benchmark["close"], errors="coerce")
    benchmark = benchmark.dropna(subset=["date", "benchmark_close"]).sort_values("date")
    benchmark = benchmark[["date", "benchmark_close"]].drop_duplicates(subset=["date"], keep="last")

    if portfolio.empty or benchmark.empty:
        metrics = {
            "benchmark_name": benchmark_name,
            "benchmark_alignment": "exact_date_no_forward_fill",
            "aligned_observation_count": 0,
            "dropped_portfolio_dates_without_benchmark": int(len(portfolio)),
            "portfolio_total_return": None,
            "benchmark_total_return": None,
            "excess_total_return": None,
            "portfolio_CAGR": None,
            "benchmark_CAGR": None,
            "excess_CAGR": None,
            "portfolio_max_drawdown": None,
            "benchmark_max_drawdown": None,
            "relative_drawdown": None,
            "portfolio_annual_volatility": None,
            "benchmark_annual_volatility": None,
            "portfolio_sharpe": None,
            "benchmark_sharpe": None,
            "beta": None,
            "correlation": None,
        }
        return metrics, pd.DataFrame()

    aligned = portfolio.merge(benchmark, on="date", how="inner").sort_values("date").reset_index(drop=True)
    dropped_dates = int(len(portfolio) - len(aligned))
    if len(aligned) < 2:
        metrics = {
            "benchmark_name": benchmark_name,
            "benchmark_alignment": "exact_date_no_forward_fill",
            "portfolio_start_date": portfolio.iloc[0]["date"].date().isoformat(),
            "portfolio_end_date": portfolio.iloc[-1]["date"].date().isoformat(),
            "aligned_observation_count": int(len(aligned)),
            "dropped_portfolio_dates_without_benchmark": dropped_dates,
            "portfolio_total_return": None,
            "benchmark_total_return": None,
            "excess_total_return": None,
            "portfolio_CAGR": None,
            "benchmark_CAGR": None,
            "excess_CAGR": None,
            "portfolio_max_drawdown": None,
            "benchmark_max_drawdown": None,
            "relative_drawdown": None,
            "portfolio_annual_volatility": None,
            "benchmark_annual_volatility": None,
            "portfolio_sharpe": None,
            "benchmark_sharpe": None,
            "beta": None,
            "correlation": None,
        }
        return metrics, aligned

    first = aligned.iloc[0]
    last = aligned.iloc[-1]
    aligned["portfolio_equity_aligned"] = aligned["equity"] / float(first["equity"])
    aligned["benchmark_equity"] = aligned["benchmark_close"] / float(first["benchmark_close"])
    aligned["portfolio_daily_return"] = aligned["portfolio_equity_aligned"].pct_change().fillna(0.0)
    aligned["benchmark_daily_return"] = aligned["benchmark_equity"].pct_change().fillna(0.0)
    aligned["active_return"] = aligned["portfolio_daily_return"] - aligned["benchmark_daily_return"]

    portfolio_total_return = float(last["equity"] / first["equity"] - 1.0)
    benchmark_total_return = float(last["benchmark_close"] / first["benchmark_close"] - 1.0)
    portfolio_cagr = _cagr(float(first["equity"]), float(last["equity"]), first["date"], last["date"])
    benchmark_cagr = _cagr(
        float(first["benchmark_close"]),
        float(last["benchmark_close"]),
        first["date"],
        last["date"],
    )

    paired_returns = aligned[["portfolio_daily_return", "benchmark_daily_return"]].iloc[1:].dropna()
    if len(paired_returns) > 1:
        benchmark_variance = float(paired_returns["benchmark_daily_return"].var(ddof=0))
        covariance = float(
            paired_returns["portfolio_daily_return"].cov(
                paired_returns["benchmark_daily_return"],
                ddof=0,
            )
        )
        beta = covariance / benchmark_variance if benchmark_variance > 0 else None
        correlation = float(paired_returns["portfolio_daily_return"].corr(paired_returns["benchmark_daily_return"]))
    else:
        beta = None
        correlation = None

    portfolio_dd = _max_drawdown(aligned["portfolio_equity_aligned"])
    benchmark_dd = _max_drawdown(aligned["benchmark_equity"])
    metrics = {
        "benchmark_name": benchmark_name,
        "benchmark_alignment": "exact_date_no_forward_fill",
        "portfolio_start_date": portfolio.iloc[0]["date"].date().isoformat(),
        "portfolio_end_date": portfolio.iloc[-1]["date"].date().isoformat(),
        "aligned_start_date": pd.Timestamp(first["date"]).date().isoformat(),
        "aligned_end_date": pd.Timestamp(last["date"]).date().isoformat(),
        "aligned_observation_count": int(len(aligned)),
        "dropped_portfolio_dates_without_benchmark": dropped_dates,
        "portfolio_total_return": portfolio_total_return,
        "benchmark_total_return": benchmark_total_return,
        "excess_total_return": portfolio_total_return - benchmark_total_return,
        "portfolio_CAGR": portfolio_cagr,
        "benchmark_CAGR": benchmark_cagr,
        "excess_CAGR": (portfolio_cagr - benchmark_cagr) if portfolio_cagr is not None and benchmark_cagr is not None else None,
        "portfolio_max_drawdown": portfolio_dd,
        "benchmark_max_drawdown": benchmark_dd,
        "relative_drawdown": (portfolio_dd - benchmark_dd) if portfolio_dd is not None and benchmark_dd is not None else None,
        "portfolio_annual_volatility": _annualized_volatility(aligned["portfolio_daily_return"].iloc[1:]),
        "benchmark_annual_volatility": _annualized_volatility(aligned["benchmark_daily_return"].iloc[1:]),
        "portfolio_sharpe": _sharpe(aligned["portfolio_daily_return"].iloc[1:]),
        "benchmark_sharpe": _sharpe(aligned["benchmark_daily_return"].iloc[1:]),
        "beta": beta,
        "correlation": correlation,
    }
    active_series = aligned[
        [
            "date",
            "equity",
            "portfolio_equity_aligned",
            "benchmark_close",
            "benchmark_equity",
            "portfolio_daily_return",
            "benchmark_daily_return",
            "active_return",
        ]
    ].copy()
    active_series["date"] = active_series["date"].dt.date.astype(str)
    return metrics, active_series
