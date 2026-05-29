from __future__ import annotations

import pandas as pd

MISSING_FACTOR_LABELS = {
    "relative_momentum_60": "60D Relative Momentum",
    "relative_momentum_20": "20D Relative Momentum",
    "volatility_20": "20D Volatility",
    "avg_volume_20": "20D Average Volume",
    "distance_trend_ma": "Distance From Trend MA",
    "pullback_5": "5D Pullback",
}


def render_data_quality(st, data_quality: dict) -> None:
    st.subheader("Data Quality")
    summary = data_quality.get("integrity_summary") or {}
    cols_top = st.columns(3)
    cols_top[0].metric("Status", summary.get("status", "Unknown"))
    cols_top[1].metric("Tickers", data_quality.get("ticker_count", "Unknown"))
    cols_top[2].metric("Scored", data_quality.get("scored_ticker_count", "Unknown"))
    cols_bottom = st.columns(2)
    cols_bottom[0].metric("Insufficient", data_quality.get("insufficient_data_count", "Unknown"))
    cols_bottom[1].metric("Stale", data_quality.get("stale_ticker_count", "Unknown"))

    note = data_quality.get("universe_note")
    if note:
        st.caption(note)

    st.write("Insufficient tickers")
    _render_list(st, data_quality.get("insufficient_tickers") or ["None"])
    st.write("Stale tickers")
    _render_list(st, data_quality.get("stale_tickers") or ["None"])

    missing = data_quality.get("missing_factor_by_ticker") or {}
    if missing:
        st.write("Missing factor by ticker")
        st.dataframe(missing_factor_table(missing), use_container_width=True, hide_index=True)


def missing_factor_table(missing: dict[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Ticker": ticker, "Missing Factors": ", ".join(readable_missing_factors(factors))}
            for ticker, factors in sorted(missing.items())
        ]
    )


def readable_missing_factors(factors: list[str]) -> list[str]:
    return [MISSING_FACTOR_LABELS.get(factor, factor.replace("_", " ").title()) for factor in factors]


def _render_list(st, values: list[str]) -> None:
    for value in values:
        st.markdown(f"- {value}")
