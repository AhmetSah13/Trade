from __future__ import annotations

import pandas as pd

from dashboard.views.data_quality import readable_missing_factors


SCORE_BREAKDOWN = [
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
]

DRIVER_LABELS = {
    "relative_momentum_score": "Relative Momentum",
    "trend_quality_score": "Trend Quality",
    "risk_volatility_score": "Risk / Volatility",
    "liquidity_score": "Liquidity",
    "pullback_extension_score": "Pullback / Extension",
}


def render_ticker_detail(st, ticker: str | None, scores: pd.DataFrame, explanations: dict, benchmark_context: dict) -> None:
    st.subheader("Selected Ticker Detail")
    if not ticker:
        st.caption("Select a ticker from the table to inspect details.")
        return
    row = scores[scores["ticker"].astype(str) == str(ticker)]
    item = _find_explanation(explanations, ticker)
    if row.empty or not item:
        st.warning("Ticker detail is not available in the current scoring outputs.")
        return

    record = row.iloc[0]
    cols = st.columns(5)
    cols[0].metric("Ticker", ticker)
    cols[1].metric("Label", record.get("label", "Unknown"))
    cols[2].metric("Rank", _format_rank(record.get("rank")))
    cols[3].metric("Score", _format_score(record.get("final_score")))
    cols[4].metric("Warnings", record.get("warning_count", 0))

    st.write("Score breakdown")
    st.bar_chart(score_breakdown_series(record))

    st.write("Explanation")
    st.write(item.get("human_readable_reason") or item.get("label_reason") or "No explanation available.")
    if item.get("label_reason"):
        st.caption(item["label_reason"])

    if item.get("label") == "Insufficient Data":
        st.write("Missing data reason")
        st.write(item.get("missing_data_reason") or "Required inputs are incomplete.")
        st.write("Missing factors")
        _render_list(st, readable_missing_factors(item.get("missing_factors") or []))
    else:
        st.write("Drivers")
        col_pos, col_neg = st.columns(2)
        col_pos.write("Positive drivers")
        _render_list(col_pos, [_driver_label(driver) for driver in item.get("top_positive_drivers") or []])
        col_neg.write("Constraint drivers")
        _render_list(col_neg, [_driver_label(driver) for driver in item.get("top_negative_drivers") or []])

    st.write("Factor contributions")
    contributions = factor_contribution_table(item.get("factor_contributions") or {})
    if not contributions.empty:
        st.dataframe(contributions, use_container_width=True, hide_index=True)
    else:
        st.caption("No factor contribution details available.")
    st.write("Data warnings")
    _render_list(st, item.get("data_warnings") or ["No data warnings."])
    st.write("Benchmark context")
    st.caption(_benchmark_summary(benchmark_context))
    st.write("Model limitations")
    _render_list(st, item.get("model_limitations") or [])

    with st.expander("Advanced raw data"):
        st.json(item)


def _find_explanation(explanations: dict, ticker: str) -> dict | None:
    for item in explanations.get("items") or []:
        if str(item.get("ticker")) == str(ticker):
            return item
    return None


def score_breakdown_series(record: pd.Series) -> pd.Series:
    return pd.Series({_driver_label(column): round(_safe_float(record.get(column)), 2) for column in SCORE_BREAKDOWN})


def factor_contribution_table(contributions: dict) -> pd.DataFrame:
    rows = []
    for factor, value in contributions.items():
        rows.append(
            {
                "Factor": _driver_label(factor),
                "Contribution": None if pd.isna(value) else round(float(value), 2),
            }
        )
    return pd.DataFrame(rows)


def _render_list(st, values: list[str]) -> None:
    if not values:
        st.caption("None")
        return
    for value in values:
        st.markdown(f"- {value}")


def _driver_label(driver: str) -> str:
    return DRIVER_LABELS.get(driver, driver.replace("_", " ").title())


def _benchmark_summary(benchmark_context: dict) -> str:
    flags = ", ".join(benchmark_context.get("context_flags") or ["No context flags"])
    return (
        f"{benchmark_context.get('benchmark', 'Unknown')} as of "
        f"{benchmark_context.get('latest_date', 'Unknown')} - {flags}"
    )


def _safe_float(value: object) -> float:
    try:
        if pd.isna(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _format_score(value: object) -> str:
    try:
        if pd.isna(value):
            return "N/A"
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _format_rank(value: object) -> str:
    try:
        if pd.isna(value):
            return "N/A"
        return str(int(float(value)))
    except (TypeError, ValueError):
        return "N/A"
