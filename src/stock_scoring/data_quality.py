from __future__ import annotations

import pandas as pd


def build_data_quality_report(
    universe: str,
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
    return {
        "universe": universe,
        "ticker_count": ticker_count,
        "scored_ticker_count": int(scored_df["final_score"].notna().sum()),
        "insufficient_data_count": int(len(insufficient)),
        "stale_ticker_count": stale_count,
        "missing_factor_counts": missing_factor_counts,
        "benchmark_latest_date": benchmark_context.get("latest_date"),
        "universe_common_latest_date": latest_dates.min().date().isoformat() if not latest_dates.empty else None,
        "integrity_summary": {
            "status": "OK" if len(insufficient) == 0 and stale_count == 0 else "WARNING",
            "read_only_scope": "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE",
        },
    }

