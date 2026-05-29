from __future__ import annotations

import pandas as pd

from dashboard.ui_labels import display_label_with_canonical


HISTORY_TABLE_COLUMNS = [
    "run_date",
    "generated_at",
    "ticker",
    "rank",
    "final_score",
    "label",
    "warning_count",
    "data_quality_status",
    "model_version",
]


def render_score_history(st, ticker: str | None, score_history: pd.DataFrame | None) -> None:
    st.subheader("Skor Geçmişi")
    if score_history is None or score_history.empty:
        st.caption("Skor geçmişi henüz yok. Geçmiş oluşturmak için scoring export'u birden fazla kez çalıştırın.")
        return
    if not ticker:
        st.caption("Skor geçmişi için bir ticker seçin.")
        return

    ticker_history = prepare_ticker_history(score_history, ticker)
    if ticker_history.empty:
        st.caption("Seçili ticker için skor geçmişi henüz yok.")
        return

    chart_df = ticker_history.dropna(subset=["final_score"]).copy()
    if chart_df.empty:
        st.caption("Seçili ticker için tarihsel skor değerleri mevcut değil.")
    else:
        st.line_chart(chart_df.set_index("run_date")["final_score"])

    st.write("Etiket geçmişi")
    st.dataframe(format_history_table(ticker_history), use_container_width=True, hide_index=True)


def prepare_ticker_history(score_history: pd.DataFrame, ticker: str) -> pd.DataFrame:
    out = score_history[score_history["ticker"].astype(str) == str(ticker)].copy()
    if out.empty:
        return out
    out["run_date"] = pd.to_datetime(out["run_date"], errors="coerce")
    out["final_score"] = pd.to_numeric(out["final_score"], errors="coerce")
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce").astype("Int64")
    return out.sort_values(["run_date", "generated_at"])


def format_history_table(ticker_history: pd.DataFrame) -> pd.DataFrame:
    table = ticker_history[[column for column in HISTORY_TABLE_COLUMNS if column in ticker_history.columns]].copy()
    if "run_date" in table:
        table["run_date"] = pd.to_datetime(table["run_date"], errors="coerce").dt.date.astype(str)
    if "final_score" in table:
        table["final_score"] = pd.to_numeric(table["final_score"], errors="coerce").round(2)
    if "label" in table:
        table["label"] = table["label"].astype(str).map(display_label_with_canonical)
    return table.rename(
        columns={
            "run_date": "Çalıştırma Tarihi",
            "generated_at": "Üretim Zamanı",
            "ticker": "Ticker",
            "rank": "Sıra",
            "final_score": "Final Skor",
            "label": "Etiket",
            "warning_count": "Uyarı Sayısı",
            "data_quality_status": "Veri Kalitesi",
            "model_version": "Model Sürümü",
        }
    )
