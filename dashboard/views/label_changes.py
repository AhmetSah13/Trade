from __future__ import annotations

import pandas as pd

CHANGE_TABLE_COLUMNS = [
    "change_date",
    "ticker",
    "previous_label",
    "current_label",
    "previous_score",
    "current_score",
    "score_delta",
    "previous_rank",
    "current_rank",
    "rank_delta",
    "change_type",
]


def render_label_changes(st, selected_ticker: str | None, label_changes: pd.DataFrame | None) -> None:
    st.subheader("Label Changes")
    if label_changes is None or label_changes.empty:
        st.caption("Label changes are not available yet. Run scoring on multiple dates to build label change history.")
        return

    filtered = _apply_filters(st, label_changes)
    st.write("Recent label changes")
    st.dataframe(format_label_changes_table(filtered), use_container_width=True, hide_index=True)

    if selected_ticker:
        ticker_changes = prepare_ticker_label_changes(label_changes, selected_ticker)
        st.write(f"Selected ticker label changes: {selected_ticker}")
        if ticker_changes.empty:
            st.caption("No label changes are available for the selected ticker.")
        else:
            st.dataframe(format_label_changes_table(ticker_changes), use_container_width=True, hide_index=True)


def prepare_ticker_label_changes(label_changes: pd.DataFrame, ticker: str) -> pd.DataFrame:
    out = label_changes[label_changes["ticker"].astype(str) == str(ticker)].copy()
    if out.empty:
        return out
    return _sort_changes(out)


def format_label_changes_table(label_changes: pd.DataFrame) -> pd.DataFrame:
    table = label_changes[[column for column in CHANGE_TABLE_COLUMNS if column in label_changes.columns]].copy()
    for column in ["previous_score", "current_score", "score_delta"]:
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce").round(2)
    for column in ["previous_rank", "current_rank", "rank_delta"]:
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce").astype("Int64")
    return table.rename(
        columns={
            "change_date": "Change Date",
            "ticker": "Ticker",
            "previous_label": "Previous Label",
            "current_label": "Current Label",
            "previous_score": "Previous Score",
            "current_score": "Current Score",
            "score_delta": "Score Delta",
            "previous_rank": "Previous Rank",
            "current_rank": "Current Rank",
            "rank_delta": "Rank Delta",
            "change_type": "Change Type",
        }
    )


def _apply_filters(st, label_changes: pd.DataFrame) -> pd.DataFrame:
    out = label_changes.copy()
    cols = st.columns(3)
    tickers = sorted(out["ticker"].dropna().astype(str).unique().tolist()) if "ticker" in out else []
    labels = sorted(out["current_label"].dropna().astype(str).unique().tolist()) if "current_label" in out else []
    types = sorted(out["change_type"].dropna().astype(str).unique().tolist()) if "change_type" in out else []
    selected_tickers = cols[0].multiselect("Ticker changes", tickers, default=[])
    selected_labels = cols[1].multiselect("Current labels", labels, default=labels)
    selected_types = cols[2].multiselect("Change types", types, default=types)
    if selected_tickers:
        out = out[out["ticker"].astype(str).isin(selected_tickers)]
    if selected_labels:
        out = out[out["current_label"].astype(str).isin(selected_labels)]
    if selected_types:
        out = out[out["change_type"].astype(str).isin(selected_types)]
    return _sort_changes(out)


def _sort_changes(label_changes: pd.DataFrame) -> pd.DataFrame:
    out = label_changes.copy()
    out["change_date"] = pd.to_datetime(out["change_date"], errors="coerce")
    return out.sort_values(["change_date", "ticker"], ascending=[False, True])
