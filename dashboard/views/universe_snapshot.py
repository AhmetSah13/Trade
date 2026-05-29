from __future__ import annotations

UNAVAILABLE_MESSAGE = (
    "Evren snapshot raporu henüz yok. Oluşturmak için scoring export çalıştırın."
)
LOCAL_SNAPSHOT_MESSAGE = (
    "Bu evren yerel statik bir snapshot'tır. Tarihsel üyelik verisi yapılandırılmadığı için "
    "survivorship riski tamamen kontrol edilmemektedir."
)


def render_universe_snapshot(
    st,
    snapshot: dict | None,
    report: dict | None,
) -> None:
    st.subheader("Evren / Point-in-Time Durumu")
    st.caption(
        "Salt okunur evren şeffaflık raporu. Bu panel veri kapsamını ve point-in-time sınırlarını "
        "gösterir; skor veya etiketleri değiştirmez."
    )
    if snapshot is None and report is None:
        st.caption(UNAVAILABLE_MESSAGE)
        return

    snap = snapshot or {}
    pit_report = report or {}
    mode = str(snap.get("point_in_time_mode") or pit_report.get("point_in_time_mode") or "yok")
    pit_status = str(snap.get("point_in_time_status") or pit_report.get("point_in_time_status") or "yok")
    survivorship_status = str(
        snap.get("survivorship_risk_status") or pit_report.get("survivorship_risk_status") or "yok"
    )

    if mode == "local_snapshot" or pit_status == "LOCAL_SNAPSHOT_ONLY":
        st.info(LOCAL_SNAPSHOT_MESSAGE)

    cols = st.columns(4)
    cols[0].metric("Evren", snap.get("universe_display_name") or snap.get("universe") or "yok")
    cols[1].metric("Ticker sayısı", int(snap.get("ticker_count") or pit_report.get("ticker_count") or 0))
    cols[2].metric("Piyasa verisi mevcut", int(pit_report.get("market_data_available_count") or 0))
    cols[3].metric("Piyasa verisi eksik", int(pit_report.get("market_data_missing_count") or 0))

    st.write("Point-in-time yapılandırması")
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
        st.write("Uyarılar")
        for warning in warnings:
            st.caption(str(warning))

    limitations = snap.get("limitations") or pit_report.get("limitations") or []
    if limitations:
        st.write("Sınırlamalar")
        for limitation in limitations:
            st.caption(str(limitation))

    missing = snap.get("missing_from_market_data") or []
    if missing:
        st.write("Yerel piyasa verisi eksik ticker'lar")
        st.write(", ".join(str(ticker) for ticker in missing))

    next_steps = pit_report.get("recommended_next_steps") or []
    if next_steps:
        st.write("Önerilen sonraki adımlar")
        for step in next_steps:
            st.caption(str(step))
