from __future__ import annotations

import pandas as pd


def render_data_quality(st, data_quality: dict) -> None:
    st.subheader("Data Quality")
    summary = data_quality.get("integrity_summary") or {}
    cols = st.columns(5)
    cols[0].metric("Overall status", summary.get("status", "Unknown"))
    cols[1].metric("Tickers", data_quality.get("ticker_count", "Unknown"))
    cols[2].metric("Scored", data_quality.get("scored_ticker_count", "Unknown"))
    cols[3].metric("Insufficient", data_quality.get("insufficient_data_count", "Unknown"))
    cols[4].metric("Stale", data_quality.get("stale_ticker_count", "Unknown"))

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
            {"Ticker": ticker, "Missing Factors": ", ".join(factors)}
            for ticker, factors in sorted(missing.items())
        ]
    )


def _render_list(st, values: list[str]) -> None:
    for value in values:
        st.markdown(f"- {value}")
