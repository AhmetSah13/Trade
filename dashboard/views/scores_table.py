from __future__ import annotations

import pandas as pd

from dashboard.ui_labels import display_label_with_canonical


TABLE_COLUMNS = [
    "rank",
    "ticker",
    "label",
    "final_score",
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
    "warning_count",
    "data_quality_status",
]

FRIENDLY_COLUMNS = {
    "rank": "Sıra",
    "ticker": "Ticker",
    "label": "Etiket",
    "final_score": "Final Skor",
    "relative_momentum_score": "Göreli Momentum",
    "trend_quality_score": "Trend Kalitesi",
    "risk_volatility_score": "Risk / Volatilite",
    "liquidity_score": "Likidite",
    "pullback_extension_score": "Geri Çekilme / Uzanım",
    "warning_count": "Uyarı Sayısı",
    "data_quality_status": "Veri Kalitesi",
}

SCORE_COLUMNS = [
    "final_score",
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
]


def render_scores_table(st, scores: pd.DataFrame) -> str | None:
    st.subheader("Hisse Skor Tablosu")
    filtered = _apply_filters(st, scores)
    table = format_scores_table(filtered)
    st.dataframe(table, use_container_width=True, hide_index=True, column_config=_column_config())
    tickers = table["Ticker"].dropna().astype(str).tolist() if "Ticker" in table else []
    if not tickers:
        st.warning("Mevcut filtrelerle eşleşen ticker yok.")
        return None
    return st.selectbox("Seçili ticker detayı", tickers)


def format_scores_table(scores: pd.DataFrame) -> pd.DataFrame:
    table = scores[[column for column in TABLE_COLUMNS if column in scores.columns]].copy()
    if "rank" in table:
        table["rank"] = pd.to_numeric(table["rank"], errors="coerce").astype("Int64")
    if "label" in table:
        table["label"] = table["label"].astype(str).map(display_label_with_canonical)
    for column in SCORE_COLUMNS:
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce").round(2)
    return table.rename(columns=FRIENDLY_COLUMNS)


def _column_config() -> dict:
    return {
        "Final Skor": st_column_number("Final Skor"),
        "Göreli Momentum": st_column_number("Göreli Momentum"),
        "Trend Kalitesi": st_column_number("Trend Kalitesi"),
        "Risk / Volatilite": st_column_number("Risk / Volatilite"),
        "Likidite": st_column_number("Likidite"),
        "Geri Çekilme / Uzanım": st_column_number("Geri Çekilme / Uzanım"),
    }


def st_column_number(label: str) -> object:
    try:
        import streamlit as st

        return st.column_config.NumberColumn(label, format="%.2f")
    except Exception:  # pragma: no cover
        return None


def _apply_filters(st, scores: pd.DataFrame) -> pd.DataFrame:
    out = scores.copy()
    labels = sorted(out["label"].dropna().unique().tolist()) if "label" in out else []
    quality = sorted(out["data_quality_status"].dropna().unique().tolist()) if "data_quality_status" in out else []
    cols = st.columns(4)
    selected_labels = cols[0].multiselect("Etiketler", labels, default=labels, help="Sınıflandırma filtresi")
    selected_quality = cols[1].multiselect("Veri kalitesi", quality, default=quality, help="Veri kalitesi filtresi")

    score_values = pd.to_numeric(out.get("final_score"), errors="coerce")
    score_min = float(score_values.min()) if score_values.notna().any() else 0.0
    score_max = float(score_values.max()) if score_values.notna().any() else 100.0
    score_range = cols[2].slider("Skor aralığı", 0.0, 100.0, (max(0.0, score_min), min(100.0, score_max)))

    rank_values = pd.to_numeric(out.get("rank"), errors="coerce")
    rank_min = int(rank_values.min()) if rank_values.notna().any() else 1
    rank_max = int(rank_values.max()) if rank_values.notna().any() else 1
    rank_range = cols[3].slider("Sıra aralığı", rank_min, rank_max, (rank_min, rank_max))

    if selected_labels:
        out = out[out["label"].isin(selected_labels)]
    if selected_quality:
        out = out[out["data_quality_status"].isin(selected_quality)]
    out = out[score_values.between(score_range[0], score_range[1]) | score_values.isna()]
    out = out[rank_values.between(rank_range[0], rank_range[1]) | rank_values.isna()]
    return out.sort_values("rank", na_position="last")
