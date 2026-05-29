from __future__ import annotations


def render_benchmark_context(st, benchmark_context: dict) -> None:
    st.subheader("Benchmark Context")
    cols = st.columns(5)
    cols[0].metric("Benchmark", benchmark_context.get("benchmark", "Unknown"))
    cols[1].metric("Latest date", benchmark_context.get("latest_date", "Unknown"))
    cols[2].metric("20D momentum", _format_pct(benchmark_context.get("momentum_20")))
    cols[3].metric("60D momentum", _format_pct(benchmark_context.get("momentum_60")))
    cols[4].metric("20D volatility", _format_pct(benchmark_context.get("realized_volatility_20")))
    st.caption("Benchmark context helps interpret scores; it does not create an action signal.")

    flags = benchmark_context.get("context_flags") or []
    descriptions = benchmark_context.get("context_flag_descriptions") or {}
    st.write("Context flags")
    for flag in flags:
        st.markdown(f"- `{flag}`: {descriptions.get(flag, flag)}")
    st.caption(f"Data freshness: {benchmark_context.get('data_freshness_status', 'Unknown')}")


def _format_pct(value: object) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "N/A"
