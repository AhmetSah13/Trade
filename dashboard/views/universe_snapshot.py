from __future__ import annotations

UNAVAILABLE_MESSAGE = (
    "Universe snapshot report is not available yet. Run the scoring export to generate it."
)
LOCAL_SNAPSHOT_MESSAGE = (
    "This universe is a local static snapshot. Historical membership is not configured, "
    "so survivorship risk is not fully controlled."
)


def render_universe_snapshot(
    st,
    snapshot: dict | None,
    report: dict | None,
) -> None:
    st.subheader("Universe / Point-in-Time Status")
    st.caption(
        "Read-only universe transparency report. This panel describes data coverage and "
        "point-in-time limitations; it does not change scores or labels."
    )
    if snapshot is None and report is None:
        st.caption(UNAVAILABLE_MESSAGE)
        return

    snap = snapshot or {}
    pit_report = report or {}
    mode = str(snap.get("point_in_time_mode") or pit_report.get("point_in_time_mode") or "n/a")
    pit_status = str(snap.get("point_in_time_status") or pit_report.get("point_in_time_status") or "n/a")
    survivorship_status = str(
        snap.get("survivorship_risk_status") or pit_report.get("survivorship_risk_status") or "n/a"
    )

    if mode == "local_snapshot" or pit_status == "LOCAL_SNAPSHOT_ONLY":
        st.info(LOCAL_SNAPSHOT_MESSAGE)

    cols = st.columns(4)
    cols[0].metric("Universe", snap.get("universe_display_name") or snap.get("universe") or "n/a")
    cols[1].metric("Ticker count", int(snap.get("ticker_count") or pit_report.get("ticker_count") or 0))
    cols[2].metric("Market data available", int(pit_report.get("market_data_available_count") or 0))
    cols[3].metric("Market data missing", int(pit_report.get("market_data_missing_count") or 0))

    st.write("Point-in-time configuration")
    st.json(
        {
            "point_in_time_mode": mode,
            "point_in_time_status": pit_status,
            "survivorship_risk_status": survivorship_status,
            "universe_source": snap.get("universe_source"),
            "universe_as_of_date": snap.get("universe_as_of_date"),
            "benchmark": snap.get("benchmark"),
            "benchmark_available": bool(snap.get("benchmark_available")),
            "historical_membership_available": bool(pit_report.get("historical_membership_available")),
            "historical_membership_file": pit_report.get("historical_membership_file"),
        }
    )

    warnings = pit_report.get("warnings") or []
    if warnings:
        st.write("Warnings")
        for warning in warnings:
            st.caption(str(warning))

    limitations = snap.get("limitations") or pit_report.get("limitations") or []
    if limitations:
        st.write("Limitations")
        for limitation in limitations:
            st.caption(str(limitation))

    missing = snap.get("missing_from_market_data") or []
    if missing:
        st.write("Tickers missing local market data")
        st.write(", ".join(str(ticker) for ticker in missing))

    next_steps = pit_report.get("recommended_next_steps") or []
    if next_steps:
        st.write("Recommended next steps")
        for step in next_steps:
            st.caption(str(step))
