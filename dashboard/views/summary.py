from __future__ import annotations

import pandas as pd


READ_ONLY_SCOPE = "Read-only research classification · Not investment advice · No orders · No broker"


def render_summary(st, scores: pd.DataFrame, data_quality: dict, explanations: dict) -> None:
    st.info(READ_ONLY_SCOPE)
    st.subheader("Run Summary")
    run_date = _first_value(scores, "run_date") or explanations.get("run_date", "Unknown")
    benchmark = _first_value(scores, "benchmark") or explanations.get("benchmark", "Unknown")
    universe_display = data_quality.get("universe_display_name") or explanations.get("universe_display_name") or "Unknown"
    universe_note = data_quality.get("universe_note") or explanations.get("universe_note")

    cols = st.columns(5)
    cols[0].metric("Run date", run_date)
    cols[1].metric("Universe", universe_display)
    cols[2].metric("Benchmark", benchmark)
    cols[3].metric("Tickers", data_quality.get("ticker_count", len(scores)))
    cols[4].metric("Scored", data_quality.get("scored_ticker_count", scores["final_score"].notna().sum()))
    if universe_note:
        st.caption(universe_note)
    st.caption(explanations.get("read_only_scope", "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE"))


def render_label_distribution(st, scores: pd.DataFrame) -> None:
    st.subheader("Label Distribution")
    labels = ["Candidate", "Watchlist", "Avoid", "Insufficient Data"]
    counts = scores["label"].value_counts().reindex(labels, fill_value=0)
    cols = st.columns(len(labels))
    for col, label in zip(cols, labels):
        col.metric(label, int(counts[label]))
    st.bar_chart(counts)
    st.caption(
        "Candidate count is intentionally selective. Names outside Candidate may still have strong individual factors, "
        "but did not meet the combined rank, score, quality, and volatility conditions."
    )


def _first_value(df: pd.DataFrame, column: str) -> str | None:
    if column not in df or df.empty:
        return None
    value = df[column].dropna()
    return None if value.empty else str(value.iloc[0])

