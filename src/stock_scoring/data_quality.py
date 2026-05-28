from __future__ import annotations

import pandas as pd


def build_data_quality_report(
    universe: str,
    universe_display_name: str,
    universe_note: str | None,
    ticker_count: int,
    scored_df: pd.DataFrame,
    benchmark_context: dict,
) -> dict:
    insufficient = scored_df[scored_df["label"] == "Insufficient Data"]
    latest_dates = pd.to_datetime(scored_df["latest_date"], errors="coerce").dropna()
    missing_factor_counts = {}
    for column in [
        "relative_momentum_60",
        "relative_momentum_20",
        "volatility_20",
        "avg_volume_20",
        "distance_trend_ma",
        "pullback_5",
    ]:
        missing_factor_counts[column] = int(pd.to_numeric(scored_df[column], errors="coerce").isna().sum())

    stale_count = int(scored_df["data_warnings"].apply(lambda warnings: "STALE_TICKER_DATA" in (warnings or [])).sum())
    stale_tickers = _tickers_with_warning(scored_df, "STALE_TICKER_DATA")
    return {
        "universe": universe,
        "universe_display_name": universe_display_name,
        "universe_note": universe_note,
        "ticker_count": ticker_count,
        "scored_ticker_count": int(scored_df["final_score"].notna().sum()),
        "insufficient_data_count": int(len(insufficient)),
        "insufficient_tickers": insufficient["ticker"].tolist(),
        "stale_ticker_count": stale_count,
        "stale_tickers": stale_tickers,
        "missing_factor_counts": missing_factor_counts,
        "missing_factor_by_ticker": _missing_factor_by_ticker(scored_df),
        "benchmark_latest_date": benchmark_context.get("latest_date"),
        "universe_common_latest_date": latest_dates.min().date().isoformat() if not latest_dates.empty else None,
        "integrity_summary": {
            "status": "OK" if len(insufficient) == 0 and stale_count == 0 else "WARNING",
            "read_only_scope": "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE",
        },
    }


def _tickers_with_warning(scored_df: pd.DataFrame, warning: str) -> list[str]:
    mask = scored_df["data_warnings"].apply(lambda warnings: warning in (warnings or []))
    return scored_df.loc[mask, "ticker"].tolist()


def _missing_factor_by_ticker(scored_df: pd.DataFrame) -> dict[str, list[str]]:
    factors = [
        "relative_momentum_60",
        "relative_momentum_20",
        "volatility_20",
        "avg_volume_20",
        "distance_trend_ma",
        "pullback_5",
    ]
    result = {}
    for _, row in scored_df.iterrows():
        missing = [factor for factor in factors if factor in row and pd.isna(row[factor])]
        if missing:
            result[row["ticker"]] = missing
    return result
