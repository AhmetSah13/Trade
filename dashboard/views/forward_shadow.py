from __future__ import annotations

import altair as alt
import pandas as pd

from dashboard.ui_labels import display_label_with_canonical, display_forward_status, display_data_quality_status

UNAVAILABLE_MESSAGE = (
    "İleri dönem gölge izleme kaydı henüz yok. Kayıt oluşturmak için scoring export çalıştırın."
)


def render_forward_shadow(
    st,
    registry: pd.DataFrame | None,
    outcomes: pd.DataFrame | None,
    selected_ticker: str | None,
) -> None:
    st.subheader("İleri Dönem Gölge İzleme")
    st.caption(
        "Model sınıflandırmaları için salt okunur ileri dönem gözlem kayıtları. "
        "Bu satırlar emir, pozisyon veya yatırım tavsiyesi değildir."
    )
    if registry is None or registry.empty:
        st.caption(UNAVAILABLE_MESSAGE)
        return

    outcome_df = outcomes.copy() if outcomes is not None else pd.DataFrame()
    summary = tracking_summary(registry, outcome_df)
    cols = st.columns(4)
    cols[0].metric("Kayıt defteri satırı", summary["registry_count"])
    cols[1].metric("Bekleyen gözlemler", summary["pending_count"])
    cols[2].metric("Tamamlanan gözlemler", summary["completed_count"])
    cols[3].metric("Eksik veri gözlemleri", summary["missing_data_count"])

    if not outcome_df.empty:
        st.write("Horizon bazında gözlem durumu (işlem günü)")
        horizon_chart = (
            alt.Chart(outcome_status_by_horizon(outcome_df))
            .mark_bar()
            .encode(
                x=alt.X("horizon_days:O", title="Horizon (gün)"),
                y=alt.Y("Count:Q", title="Adet"),
                color=alt.Color("outcome_status:N", title="Durum"),
                tooltip=["horizon_days", "outcome_status", "Count"],
            )
            .properties(height=220)
        )
        st.altair_chart(horizon_chart, use_container_width=True)

    st.write("Son izleme kayıtları")
    st.dataframe(format_registry_table(registry), use_container_width=True, hide_index=True)

    if selected_ticker:
        st.write(f"{selected_ticker} için ham ileri dönem gözlemleri")
        ticker_outcomes = prepare_ticker_outcomes(outcome_df, selected_ticker)
        if ticker_outcomes.empty:
            st.caption("Seçili ticker için ileri dönem gözlem satırı henüz yok.")
        else:
            st.dataframe(format_outcomes_table(ticker_outcomes), use_container_width=True, hide_index=True)


def tracking_summary(registry: pd.DataFrame, outcomes: pd.DataFrame) -> dict[str, int]:
    summary = {
        "registry_count": int(len(registry)),
        "pending_count": 0,
        "completed_count": 0,
        "missing_data_count": 0,
    }
    if outcomes.empty or "outcome_status" not in outcomes.columns:
        return summary
    status = outcomes["outcome_status"].astype(str)
    summary["pending_count"] = int((status == "PENDING").sum())
    summary["completed_count"] = int((status == "COMPLETED").sum())
    summary["missing_data_count"] = int((status == "MISSING_DATA").sum())
    return summary


def outcome_status_by_horizon(outcomes: pd.DataFrame) -> pd.DataFrame:
    if outcomes.empty:
        return pd.DataFrame(columns=["horizon_days", "outcome_status", "Count"])
    grouped = (
        outcomes.groupby(["horizon_days", "outcome_status"], dropna=False)
        .size()
        .reset_index(name="Count")
        .sort_values(["horizon_days", "outcome_status"])
    )
    grouped["horizon_days"] = grouped["horizon_days"].astype(str)
    grouped["outcome_status"] = grouped["outcome_status"].astype(str).map(display_forward_status)
    return grouped


def format_registry_table(registry: pd.DataFrame) -> pd.DataFrame:
    table = registry.sort_values(["run_date", "ticker"], ascending=[False, True]).head(25).copy()
    if "label" in table:
        table["label"] = table["label"].astype(str).map(display_label_with_canonical)
    if "tracking_status" in table:
        table["tracking_status"] = table["tracking_status"].astype(str).map(display_forward_status)
    if "data_quality_status" in table:
        table["data_quality_status"] = table["data_quality_status"].astype(str).map(display_data_quality_status)
    rename = {
        "run_date": "Çalıştırma Tarihi",
        "ticker": "Ticker",
        "label": "Etiket",
        "rank": "Sıra",
        "final_score": "Final Skor",
        "tracking_status": "İzleme Durumu",
        "data_quality_status": "Veri Kalitesi",
        "warning_count": "Uyarılar",
    }
    columns = [column for column in rename if column in table.columns]
    out = table[columns].rename(columns=rename)
    if "Final Skor" in out.columns:
        out["Final Skor"] = pd.to_numeric(out["Final Skor"], errors="coerce").round(2)
    return out


def prepare_ticker_outcomes(outcomes: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if outcomes.empty:
        return outcomes
    return outcomes[outcomes["ticker"].astype(str) == str(ticker)].copy()


def format_outcomes_table(outcomes: pd.DataFrame) -> pd.DataFrame:
    table = outcomes.sort_values(["run_date", "horizon_days"], ascending=[False, True]).copy()
    if "label_at_run" in table:
        table["label_at_run"] = table["label_at_run"].astype(str).map(display_label_with_canonical)
    if "outcome_status" in table:
        table["outcome_status"] = table["outcome_status"].astype(str).map(display_forward_status)
    rename = {
        "run_date": "Çalıştırma Tarihi",
        "horizon_days": "Horizon (gün)",
        "entry_date": "Giriş Tarihi",
        "outcome_date": "Gözlem Tarihi",
        "forward_return": "İleri Dönem Getirisi",
        "benchmark_forward_return": "Benchmark İleri Dönem Getirisi",
        "excess_forward_return": "Benchmark Göreli İleri Dönem Gözlemi",
        "outcome_status": "Gözlem Durumu",
        "label_at_run": "Çalıştırma Anı Etiketi",
    }
    columns = [column for column in rename if column in table.columns]
    out = table[columns].rename(columns=rename)
    for column in (
        "İleri Dönem Getirisi",
        "Benchmark İleri Dönem Getirisi",
        "Benchmark Göreli İleri Dönem Gözlemi",
    ):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").round(6)
    return out
