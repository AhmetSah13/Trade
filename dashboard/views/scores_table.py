from __future__ import annotations

import pandas as pd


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
    "rank": "Rank",
    "ticker": "Ticker",
    "label": "Label",
    "final_score": "Final Score",
    "relative_momentum_score": "Relative Momentum",
    "trend_quality_score": "Trend Quality",
    "risk_volatility_score": "Risk / Volatility",
    "liquidity_score": "Liquidity",
    "pullback_extension_score": "Pullback / Extension",
    "warning_count": "Warning Count",
    "data_quality_status": "Data Quality Status",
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
    st.subheader("Stock Scores Table")
    filtered = _apply_filters(st, scores)
    table = format_scores_table(filtered)
    st.dataframe(table, use_container_width=True, hide_index=True, column_config=_column_config())
    tickers = table["Ticker"].dropna().astype(str).tolist() if "Ticker" in table else []
    if not tickers:
        st.warning("No tickers match the current filters.")
        return None
    return st.selectbox("Selected ticker detail", tickers)


def format_scores_table(scores: pd.DataFrame) -> pd.DataFrame:
    table = scores[[column for column in TABLE_COLUMNS if column in scores.columns]].copy()
    if "rank" in table:
        table["rank"] = pd.to_numeric(table["rank"], errors="coerce").astype("Int64")
    for column in SCORE_COLUMNS:
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce").round(2)
    return table.rename(columns=FRIENDLY_COLUMNS)


def _column_config() -> dict:
    return {
        "Final Score": st_column_number("Final Score"),
        "Relative Momentum": st_column_number("Relative Momentum"),
        "Trend Quality": st_column_number("Trend Quality"),
        "Risk / Volatility": st_column_number("Risk / Volatility"),
        "Liquidity": st_column_number("Liquidity"),
        "Pullback / Extension": st_column_number("Pullback / Extension"),
    }


def st_column_number(label: str) -> object:
    try:
        import streamlit as st

        return st.column_config.NumberColumn(label, format="%.2f")
    except Exception:  # pragma: no cover - defensive fallback outside Streamlit runtime
        return None


def _apply_filters(st, scores: pd.DataFrame) -> pd.DataFrame:
    out = scores.copy()
    labels = sorted(out["label"].dropna().unique().tolist()) if "label" in out else []
    quality = sorted(out["data_quality_status"].dropna().unique().tolist()) if "data_quality_status" in out else []
    cols = st.columns(4)
    selected_labels = cols[0].multiselect("Labels", labels, default=labels, help="Classification filter")
    selected_quality = cols[1].multiselect("Quality", quality, default=quality, help="Data quality filter")

    score_values = pd.to_numeric(out.get("final_score"), errors="coerce")
    score_min = float(score_values.min()) if score_values.notna().any() else 0.0
    score_max = float(score_values.max()) if score_values.notna().any() else 100.0
    score_range = cols[2].slider("Score range", 0.0, 100.0, (max(0.0, score_min), min(100.0, score_max)))

    rank_values = pd.to_numeric(out.get("rank"), errors="coerce")
    rank_min = int(rank_values.min()) if rank_values.notna().any() else 1
    rank_max = int(rank_values.max()) if rank_values.notna().any() else 1
    rank_range = cols[3].slider("Rank range", rank_min, rank_max, (rank_min, rank_max))

    if selected_labels:
        out = out[out["label"].isin(selected_labels)]
    if selected_quality:
        out = out[out["data_quality_status"].isin(selected_quality)]
    out = out[score_values.between(score_range[0], score_range[1]) | score_values.isna()]
    out = out[rank_values.between(rank_range[0], rank_range[1]) | rank_values.isna()]
    return out.sort_values("rank", na_position="last")
