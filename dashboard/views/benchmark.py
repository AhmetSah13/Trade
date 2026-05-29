from __future__ import annotations

from dashboard.ui_labels import (
    display_benchmark_flag,
    display_benchmark_flag_description,
    display_data_freshness_status,
)


def render_benchmark_context(st, benchmark_context: dict, *, summary: bool = False) -> None:
    if summary:
        st.subheader("Benchmark Bağlamı (Özet)")
        cols_top = st.columns(2)
        cols_top[0].metric("Benchmark", benchmark_context.get("benchmark", "Bilinmiyor"))
        cols_top[1].metric("Tarih", benchmark_context.get("latest_date", "Bilinmiyor"))
        cols_bottom = st.columns(3)
        cols_bottom[0].metric("20G Mom", _format_pct(benchmark_context.get("momentum_20")))
        cols_bottom[1].metric("60G Mom", _format_pct(benchmark_context.get("momentum_60")))
        cols_bottom[2].metric("20G Vol", _format_pct(benchmark_context.get("realized_volatility_20")))
        flags = ", ".join(
            display_benchmark_flag(flag) for flag in (benchmark_context.get("context_flags") or [])
        ) or "Bağlam bayrağı yok"
        st.caption(
            "Benchmark bağlamı skorları yorumlamaya yardımcı olur; aksiyon sinyali üretmez. "
            f"Bayraklar: {flags}"
        )
        st.caption(
            f"Veri tazeliği: {display_data_freshness_status(benchmark_context.get('data_freshness_status', 'Bilinmiyor'))}"
        )
        return

    st.subheader("Benchmark Bağlamı")
    cols_top = st.columns(2)
    cols_top[0].metric("Benchmark", benchmark_context.get("benchmark", "Bilinmiyor"))
    cols_top[1].metric("Tarih", benchmark_context.get("latest_date", "Bilinmiyor"))
    cols_bottom = st.columns(3)
    cols_bottom[0].metric("20G Mom", _format_pct(benchmark_context.get("momentum_20")))
    cols_bottom[1].metric("60G Mom", _format_pct(benchmark_context.get("momentum_60")))
    cols_bottom[2].metric("20G Vol", _format_pct(benchmark_context.get("realized_volatility_20")))
    st.caption("Benchmark bağlamı skorları yorumlamaya yardımcı olur; aksiyon sinyali üretmez.")

    flags = benchmark_context.get("context_flags") or []
    descriptions = benchmark_context.get("context_flag_descriptions") or {}
    st.write("Bağlam bayrakları")
    for flag in flags:
        st.markdown(
            f"- {display_benchmark_flag(flag)}: "
            f"{display_benchmark_flag_description(descriptions.get(flag, flag))}"
        )
    st.caption(
        f"Veri tazeliği: {display_data_freshness_status(benchmark_context.get('data_freshness_status', 'Bilinmiyor'))}"
    )


def render_benchmark_context_summary(st, benchmark_context: dict) -> None:
    render_benchmark_context(st, benchmark_context, summary=True)


def _format_pct(value: object) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "Yok"
