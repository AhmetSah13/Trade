from __future__ import annotations

import pandas as pd

from dashboard.ui_labels import display_label_with_canonical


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
    st.subheader("Etiket Değişimleri")
    if label_changes is None or label_changes.empty:
        st.caption("Etiket değişimleri henüz yok. Birden fazla tarihte scoring çalıştırarak geçmiş oluşturun.")
        return

    filtered = _apply_filters(st, label_changes)
    st.write("Son etiket değişimleri")
    st.dataframe(format_label_changes_table(filtered), use_container_width=True, hide_index=True)

    if selected_ticker:
        ticker_changes = prepare_ticker_label_changes(label_changes, selected_ticker)
        st.write(f"Seçili ticker etiket değişimleri: {selected_ticker}")
        if ticker_changes.empty:
            st.caption("Seçili ticker için etiket değişimi kaydı yok.")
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
    for column in ["previous_label", "current_label"]:
        if column in table:
            table[column] = table[column].astype(str).map(display_label_with_canonical)
    return table.rename(
        columns={
            "change_date": "Değişim Tarihi",
            "ticker": "Ticker",
            "previous_label": "Önceki Etiket",
            "current_label": "Güncel Etiket",
            "previous_score": "Önceki Skor",
            "current_score": "Güncel Skor",
            "score_delta": "Skor Farkı",
            "previous_rank": "Önceki Sıra",
            "current_rank": "Güncel Sıra",
            "rank_delta": "Sıra Farkı",
            "change_type": "Değişim Türü",
        }
    )


def _apply_filters(st, label_changes: pd.DataFrame) -> pd.DataFrame:
    out = label_changes.copy()
    cols = st.columns(3)
    tickers = sorted(out["ticker"].dropna().astype(str).unique().tolist()) if "ticker" in out else []
    labels = sorted(out["current_label"].dropna().astype(str).unique().tolist()) if "current_label" in out else []
    types = sorted(out["change_type"].dropna().astype(str).unique().tolist()) if "change_type" in out else []
    selected_tickers = cols[0].multiselect("Ticker değişimleri", tickers, default=[])
    selected_labels = cols[1].multiselect("Güncel etiketler", labels, default=labels)
    selected_types = cols[2].multiselect("Değişim türleri", types, default=types)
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
