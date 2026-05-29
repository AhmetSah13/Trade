from __future__ import annotations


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
    st.write(data_quality.get("insufficient_tickers") or [])
    st.write("Stale tickers")
    st.write(data_quality.get("stale_tickers") or [])

    missing = data_quality.get("missing_factor_by_ticker") or {}
    if missing:
        st.write("Missing factor by ticker")
        st.json(missing)

