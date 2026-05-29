from __future__ import annotations

import altair as alt
import pandas as pd

from dashboard.ui_labels import display_label_with_canonical, display_sample_note

NO_COMPLETED_MESSAGE = (
    "Henüz tamamlanmış ileri dönem gözlemi yok. Etiket düzeyinde özet için gelecekteki piyasa verisi gerekir."
)
PENDING_ONLY_MESSAGE = (
    "İleri dönem izleme kayıtları var, ancak horizon süreleri henüz tamamlanmadı."
)
UNAVAILABLE_MESSAGE = (
    "Etiket düzeyinde gözlem özeti henüz yok. Kayıt oluşturmak için scoring export çalıştırın."
)


def render_label_forward_summary(st, summary: pd.DataFrame | None) -> None:
    st.subheader("Etiket Bazında İleri Dönem Gözlemleri")
    st.caption(
        "Tamamlanan ve bekleyen ileri dönem gözlem kayıtlarının salt okunur etiket özeti. "
        "Bu panel karar veya işlem üretmez."
    )
    if summary is None or summary.empty:
        st.caption(UNAVAILABLE_MESSAGE)
        return

    frame = summary.copy()
    totals = observation_totals(frame)
    cols = st.columns(4)
    cols[0].metric("Tamamlanan gözlemler", totals["completed_count"])
    cols[1].metric("Bekleyen gözlemler", totals["pending_count"])
    cols[2].metric("Eksik veri gözlemleri", totals["missing_data_count"])
    cols[3].metric("Yetersiz veri gözlemleri", totals["insufficient_data_count"])

    completed_total = totals["completed_count"]
    pending_total = totals["pending_count"]
    if completed_total == 0 and pending_total > 0:
        st.info(PENDING_ONLY_MESSAGE)
    elif completed_total == 0:
        st.info(NO_COMPLETED_MESSAGE)
        _render_status_table(st, frame)
        _render_sample_notes(st, frame)
        return

    st.write("Etiket × horizon gözlem özeti")
    st.dataframe(format_summary_table(frame), use_container_width=True, hide_index=True)

    chart_df = chart_data(frame)
    if not chart_df.empty:
        st.write("Ortalama ileri dönem gözlemi ve benchmark göreli gözlem")
        chart = (
            alt.Chart(chart_df)
            .transform_fold(
                ["average_forward_return", "average_excess_forward_return"],
                as_=["metric", "value"],
            )
            .mark_bar()
            .encode(
                x=alt.X("label_horizon:N", title="Etiket × horizon (gün)"),
                y=alt.Y("value:Q", title="Ortalama gözlem"),
                color=alt.Color(
                    "metric:N",
                    title="Metrik",
                    scale=alt.Scale(
                        domain=["average_forward_return", "average_excess_forward_return"],
                        range=["#4C78A8", "#72B7B2"],
                    ),
                    legend=alt.Legend(
                        labelExpr=(
                            "datum.value == 'average_forward_return' ? "
                            "'Ortalama ileri dönem gözlemi' : "
                            "'Ortalama benchmark göreli gözlem'"
                        ),
                    ),
                ),
                xOffset="metric:N",
                tooltip=[
                    alt.Tooltip("label_at_run:N", title="Çalıştırma anı etiketi"),
                    alt.Tooltip("horizon_days:O", title="Horizon (gün)"),
                    alt.Tooltip("metric:N", title="Metrik"),
                    alt.Tooltip("value:Q", title="Ortalama", format=".4f"),
                    alt.Tooltip("completed_count:Q", title="Tamamlanan örneklem"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)

    _render_sample_notes(st, frame)
    _render_status_table(st, frame)


def observation_totals(summary: pd.DataFrame) -> dict[str, int]:
    return {
        "completed_count": int(summary["completed_count"].fillna(0).sum()),
        "pending_count": int(summary["pending_count"].fillna(0).sum()),
        "missing_data_count": int(summary["missing_data_count"].fillna(0).sum()),
        "insufficient_data_count": int(summary["insufficient_data_count"].fillna(0).sum()),
    }


def format_summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    table = summary.copy()
    if "label_at_run" in table:
        table["label_at_run"] = table["label_at_run"].astype(str).map(display_label_with_canonical)
    table["label_horizon"] = (
        table["label_at_run"].astype(str) + " / " + table["horizon_days"].astype(str) + "g"
    )
    display_columns = [
        "label_at_run",
        "horizon_days",
        "total_observations",
        "completed_count",
        "pending_count",
        "missing_data_count",
        "insufficient_data_count",
        "average_forward_return",
        "average_excess_forward_return",
        "positive_forward_observation_rate",
        "positive_excess_observation_rate",
        "sample_note",
    ]
    out = table[display_columns].rename(
        columns={
            "label_at_run": "Çalıştırma anı etiketi",
            "horizon_days": "Horizon (gün)",
            "total_observations": "Toplam gözlem",
            "completed_count": "Tamamlanan",
            "pending_count": "Bekleyen",
            "missing_data_count": "Eksik veri",
            "insufficient_data_count": "Yetersiz veri",
            "average_forward_return": "Ort. ileri dönem gözlemi",
            "average_excess_forward_return": "Ort. benchmark göreli gözlem",
            "positive_forward_observation_rate": "Pozitif ileri dönem gözlem oranı",
            "positive_excess_observation_rate": "Pozitif benchmark göreli gözlem oranı",
            "sample_note": "Örneklem notu",
        }
    )
    numeric_cols = [
        "Ort. ileri dönem gözlemi",
        "Ort. benchmark göreli gözlem",
        "Pozitif ileri dönem gözlem oranı",
        "Pozitif benchmark göreli gözlem oranı",
    ]
    for column in numeric_cols:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").round(4)
    if "Örneklem notu" in out.columns:
        out["Örneklem notu"] = out["Örneklem notu"].astype(str).map(display_sample_note)
    return out


def chart_data(summary: pd.DataFrame) -> pd.DataFrame:
    frame = summary.copy()
    frame = frame[frame["completed_count"].fillna(0) > 0]
    if frame.empty:
        return pd.DataFrame()
    if "label_at_run" in frame:
        frame["label_at_run"] = frame["label_at_run"].astype(str).map(display_label_with_canonical)
    frame["label_horizon"] = (
        frame["label_at_run"].astype(str) + " / " + frame["horizon_days"].astype(str) + "g"
    )
    return frame[
        [
            "label_horizon",
            "label_at_run",
            "horizon_days",
            "average_forward_return",
            "average_excess_forward_return",
            "completed_count",
        ]
    ]


def _render_sample_notes(st, summary: pd.DataFrame) -> None:
    notes = sorted({str(value) for value in summary["sample_note"].dropna().unique() if str(value)})
    if not notes:
        return
    st.write("Örneklem notları")
    for note in notes:
        st.caption(display_sample_note(note))


def _render_status_table(st, summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    status = (
        summary.groupby(["label_at_run", "horizon_days"], dropna=False)[
            ["completed_count", "pending_count", "missing_data_count", "insufficient_data_count"]
        ]
        .sum()
        .reset_index()
    )
    if status.empty:
        return
    if "label_at_run" in status:
        status["label_at_run"] = status["label_at_run"].astype(str).map(display_label_with_canonical)
    st.write("Etiket ve horizon bazında gözlem sayıları")
    st.dataframe(status, use_container_width=True, hide_index=True)
