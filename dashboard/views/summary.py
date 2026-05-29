from __future__ import annotations

import altair as alt
import pandas as pd

from dashboard.ui_labels import (
    READ_ONLY_BANNER,
    display_label,
    display_read_only_scope,
    display_universe_display_name,
    display_universe_note,
)

LABEL_ORDER = ["Candidate", "Watchlist", "Avoid", "Insufficient Data"]
LABEL_COLORS = {
    "Candidate": "#1f9bb4",
    "Watchlist": "#6b7f93",
    "Avoid": "#d8a24a",
    "Insufficient Data": "#9aa0a6",
}


def render_summary(st, scores: pd.DataFrame, data_quality: dict, explanations: dict) -> None:
    st.info(READ_ONLY_BANNER)
    st.subheader("Çalıştırma Özeti")
    run_date = _first_value(scores, "run_date") or explanations.get("run_date", "Bilinmiyor")
    benchmark = _first_value(scores, "benchmark") or explanations.get("benchmark", "Bilinmiyor")
    universe_display = display_universe_display_name(
        data_quality.get("universe_display_name") or explanations.get("universe_display_name") or "Bilinmiyor"
    )
    universe_note = data_quality.get("universe_note") or explanations.get("universe_note")

    cols_top = st.columns(3)
    cols_top[0].metric("Tarih", run_date)
    cols_top[1].metric("Benchmark", benchmark)
    cols_top[2].metric("Ticker sayısı", data_quality.get("ticker_count", len(scores)))
    cols_bottom = st.columns(2)
    cols_bottom[0].metric("Skorlanan", data_quality.get("scored_ticker_count", scores["final_score"].notna().sum()))
    cols_bottom[1].metric("Evren", _short_universe(universe_display))
    st.caption(f"Evren: {universe_display}")
    if universe_note:
        st.caption(display_universe_note(universe_note))
    st.caption(
        display_read_only_scope(
            explanations.get("read_only_scope", "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE")
        )
    )


def render_label_distribution(st, scores: pd.DataFrame) -> None:
    st.subheader("Etiket Dağılımı")
    counts = label_distribution(scores)
    cols = st.columns(len(LABEL_ORDER))
    for col, label in zip(cols, LABEL_ORDER):
        col.metric(display_label(label), int(counts[label]))
    chart_data = label_distribution_chart_data(scores)
    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Label:N", sort=alt.SortField(field="Order", order="ascending"), title=None),
            y=alt.Y("Count:Q", title="Adet"),
            color=alt.Color(
                "Label:N",
                scale=alt.Scale(domain=chart_data["Label"].tolist(), range=chart_data["Color"].tolist()),
                legend=None,
            ),
            tooltip=["Label", "Count"],
        )
        .properties(height=220)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "Aday sayısı bilinçli olarak seçicidir. Aday dışındaki isimler güçlü tekil faktörlere sahip "
        "olabilir; ancak birleşik sıra, skor, veri kalitesi ve volatilite koşullarını birlikte karşılamamış olabilir."
    )


def label_distribution(scores: pd.DataFrame) -> pd.Series:
    return scores["label"].value_counts().reindex(LABEL_ORDER, fill_value=0)


def label_distribution_chart_data(scores: pd.DataFrame) -> pd.DataFrame:
    counts = label_distribution(scores)
    labels = [display_label(label) for label in LABEL_ORDER]
    return pd.DataFrame(
        {
            "Label": labels,
            "Count": [int(counts[label]) for label in LABEL_ORDER],
            "Order": list(range(len(LABEL_ORDER))),
            "Color": [LABEL_COLORS[label] for label in LABEL_ORDER],
        }
    )


def _first_value(df: pd.DataFrame, column: str) -> str | None:
    if column not in df or df.empty:
        return None
    value = df[column].dropna()
    return None if value.empty else str(value.iloc[0])


def _short_universe(universe: str) -> str:
    return universe.replace("local scoring subset", "yerel alt küme")
