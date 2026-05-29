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


def render_scores_table(st, scores: pd.DataFrame) -> str | None:
    st.subheader("Stock Scores Table")
    filtered = _apply_filters(st, scores)
    table = filtered[[column for column in TABLE_COLUMNS if column in filtered.columns]].copy()
    st.dataframe(table, use_container_width=True, hide_index=True)
    tickers = table["ticker"].dropna().astype(str).tolist() if "ticker" in table else []
    if not tickers:
        st.warning("No tickers match the current filters.")
        return None
    return st.selectbox("Selected ticker detail", tickers)


def _apply_filters(st, scores: pd.DataFrame) -> pd.DataFrame:
    out = scores.copy()
    labels = sorted(out["label"].dropna().unique().tolist()) if "label" in out else []
    quality = sorted(out["data_quality_status"].dropna().unique().tolist()) if "data_quality_status" in out else []
    cols = st.columns(4)
    selected_labels = cols[0].multiselect("Label", labels, default=labels)
    selected_quality = cols[1].multiselect("Data quality", quality, default=quality)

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

