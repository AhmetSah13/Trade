from __future__ import annotations


def render_benchmark_context(st, benchmark_context: dict) -> None:
    st.subheader("Benchmark Context")
    cols_top = st.columns(2)
    cols_top[0].metric("Benchmark", benchmark_context.get("benchmark", "Unknown"))
    cols_top[1].metric("Date", benchmark_context.get("latest_date", "Unknown"))
    cols_bottom = st.columns(3)
    cols_bottom[0].metric("20D Mom", _format_pct(benchmark_context.get("momentum_20")))
    cols_bottom[1].metric("60D Mom", _format_pct(benchmark_context.get("momentum_60")))
    cols_bottom[2].metric("20D Vol", _format_pct(benchmark_context.get("realized_volatility_20")))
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
