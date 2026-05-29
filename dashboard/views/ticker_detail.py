from __future__ import annotations

import pandas as pd


SCORE_BREAKDOWN = [
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
]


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
    cols[3].metric("Final score", _format_score(record.get("final_score")))
    cols[4].metric("Warnings", record.get("warning_count", 0))

    st.write("Score breakdown")
    st.bar_chart(pd.Series({column: _safe_float(record.get(column)) for column in SCORE_BREAKDOWN}))

    st.write("Explanation")
    st.write(item.get("human_readable_reason") or item.get("label_reason") or "No explanation available.")
    if item.get("label_reason"):
        st.caption(item["label_reason"])

    if item.get("label") == "Insufficient Data":
        st.write("Missing data reason")
        st.write(item.get("missing_data_reason") or "Required inputs are incomplete.")
        st.write("Missing factors")
        st.write(item.get("missing_factors") or [])
    else:
        st.write("Drivers")
        st.write({"top_positive_drivers": item.get("top_positive_drivers") or []})
        st.write({"top_negative_drivers": item.get("top_negative_drivers") or []})

    st.write("Factor contributions")
    st.json(item.get("factor_contributions") or {})
    st.write("Data warnings")
    st.write(item.get("data_warnings") or [])
    st.write("Benchmark context")
    st.write(
        {
            "benchmark": benchmark_context.get("benchmark"),
            "latest_date": benchmark_context.get("latest_date"),
            "context_flags": benchmark_context.get("context_flags") or [],
        }
    )
    st.write("Model limitations")
    st.write(item.get("model_limitations") or [])


def _find_explanation(explanations: dict, ticker: str) -> dict | None:
    for item in explanations.get("items") or []:
        if str(item.get("ticker")) == str(ticker):
            return item
    return None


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

