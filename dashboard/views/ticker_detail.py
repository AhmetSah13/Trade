from __future__ import annotations

import pandas as pd

from dashboard.ui_labels import (
    display_explanation_text,
    display_factor,
    display_label_with_canonical,
    display_model_limitation,
    display_benchmark_flag,
    display_data_freshness_status,
)
from dashboard.views.data_quality import readable_missing_factors


SCORE_BREAKDOWN = [
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
]


def render_ticker_detail(st, ticker: str | None, scores: pd.DataFrame, explanations: dict, benchmark_context: dict) -> None:
    st.subheader("Seçili Ticker Detayı")
    if not ticker:
        st.caption("Detay görmek için tablodan bir ticker seçin.")
        return
    row = scores[scores["ticker"].astype(str) == str(ticker)]
    item = _find_explanation(explanations, ticker)
    if row.empty or not item:
        st.warning("Ticker detayı mevcut scoring çıktılarında bulunamadı.")
        return

    record = row.iloc[0]
    cols = st.columns(5)
    cols[0].metric("Ticker", ticker)
    cols[1].metric("Etiket", display_label_with_canonical(record.get("label", "Bilinmiyor")))
    cols[2].metric("Sıra", _format_rank(record.get("rank")))
    cols[3].metric("Skor", _format_score(record.get("final_score")))
    cols[4].metric("Uyarılar", record.get("warning_count", 0))

    st.write("Skor kırılımı")
    st.bar_chart(score_breakdown_series(record))

    st.write("Açıklama")
    st.write(
        display_explanation_text(item.get("human_readable_reason"))
        or display_explanation_text(item.get("label_reason"))
        or "Açıklama mevcut değil."
    )
    if item.get("label_reason"):
        st.caption(display_explanation_text(item["label_reason"]))

    if item.get("label") == "Insufficient Data":
        st.write("Eksik veri gerekçesi")
        st.write(display_explanation_text(item.get("missing_data_reason")) or "Gerekli girdiler eksik.")
        st.write("Eksik faktörler")
        _render_list(st, readable_missing_factors(item.get("missing_factors") or []))
    else:
        st.write("Sürücüler")
        col_pos, col_neg = st.columns(2)
        col_pos.write("Olumlu sürücüler")
        _render_list(col_pos, [display_factor(driver) for driver in item.get("top_positive_drivers") or []])
        col_neg.write("Kısıtlayıcı sürücüler")
        _render_list(col_neg, [display_factor(driver) for driver in item.get("top_negative_drivers") or []])

    st.write("Faktör katkıları")
    contributions = factor_contribution_table(item.get("factor_contributions") or {})
    if not contributions.empty:
        st.dataframe(contributions, use_container_width=True, hide_index=True)
    else:
        st.caption("Faktör katkı detayı mevcut değil.")
    st.write("Veri uyarıları")
    _render_list(st, item.get("data_warnings") or ["Veri uyarısı yok."])
    st.write("Benchmark bağlamı")
    st.caption(_benchmark_summary(benchmark_context))
    st.write("Model sınırları")
    _render_list(st, [display_model_limitation(item) for item in (item.get("model_limitations") or [])])

    with st.expander("Gelişmiş ham veri"):
        st.json(item)


def _find_explanation(explanations: dict, ticker: str) -> dict | None:
    for item in explanations.get("items") or []:
        if str(item.get("ticker")) == str(ticker):
            return item
    return None


def score_breakdown_series(record: pd.Series) -> pd.Series:
    return pd.Series({display_factor(column): round(_safe_float(record.get(column)), 2) for column in SCORE_BREAKDOWN})


def factor_contribution_table(contributions: dict) -> pd.DataFrame:
    rows = []
    for factor, value in contributions.items():
        rows.append(
            {
                "Faktör": display_factor(factor),
                "Katkı": None if pd.isna(value) else round(float(value), 2),
            }
        )
    return pd.DataFrame(rows)


def _render_list(st, values: list[str]) -> None:
    if not values:
        st.caption("Yok")
        return
    for value in values:
        st.markdown(f"- {value}")


def _benchmark_summary(benchmark_context: dict) -> str:
    flags = ", ".join(
        display_benchmark_flag(flag) for flag in (benchmark_context.get("context_flags") or [])
    ) or "Bağlam bayrağı yok"
    freshness = display_data_freshness_status(
        benchmark_context.get("data_freshness_status", "Bilinmiyor")
    )
    return (
        f"{benchmark_context.get('benchmark', 'Bilinmiyor')} · "
        f"{benchmark_context.get('latest_date', 'Bilinmiyor')} — {flags} · "
        f"Veri tazeliği: {freshness}"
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
            return "Yok"
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "Yok"


def _format_rank(value: object) -> str:
    try:
        if pd.isna(value):
            return "Yok"
        return str(int(float(value)))
    except (TypeError, ValueError):
        return "Yok"
