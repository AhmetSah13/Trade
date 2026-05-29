from __future__ import annotations

import altair as alt
import pandas as pd

from dashboard.ui_labels import display_label
from dashboard.views.summary import LABEL_COLORS, LABEL_ORDER

SECTOR_UNAVAILABLE_MESSAGE = (
    "Sektör kırılımı henüz yok. Ticker sektör eşlemesi yapılandırıldıktan sonra scoring export çalıştırın."
)


def render_sector_breakdown(st, sector_breakdown: pd.DataFrame | None) -> None:
    st.subheader("Sektör Kırılımı")
    if sector_breakdown is None or sector_breakdown.empty:
        st.caption(SECTOR_UNAVAILABLE_MESSAGE)
        return

    unknown_count = int((sector_breakdown["sector"].astype(str) == "Unknown").sum())
    unknown_tickers = int(sector_breakdown.loc[sector_breakdown["sector"] == "Unknown", "ticker_count"].sum())
    if unknown_count > 0:
        st.warning(
            f"{unknown_tickers} ticker, ticker_categories.csv içinde sektör eşlemesi bulunamadığı için "
            "Unknown altında gruplandı."
        )

    summary = format_sector_summary_table(sector_breakdown)
    st.write("Sektör özeti")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.write("Sektör bazında ortalama final skor")
        chart_df = sector_breakdown.dropna(subset=["average_final_score"]).copy()
        if chart_df.empty:
            st.caption("Sektör bazında ortalama final skor mevcut değil.")
        else:
            chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("sector:N", sort="-y", title="Sektör"),
                    y=alt.Y("average_final_score:Q", title="Ortalama Final Skor"),
                    tooltip=["sector", "average_final_score", "scored_ticker_count"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart, use_container_width=True)

    with right:
        st.write("Sektör bazında etiket dağılımı")
        label_chart_df = label_distribution_by_sector(sector_breakdown)
        if label_chart_df.empty:
            st.caption("Sektör bazında etiket dağılımı mevcut değil.")
        else:
            chart = (
                alt.Chart(label_chart_df)
                .mark_bar()
                .encode(
                    x=alt.X("sector:N", title="Sektör"),
                    y=alt.Y("Count:Q", title="Adet"),
                    color=alt.Color(
                        "Label:N",
                        scale=alt.Scale(
                            domain=label_chart_df["Label"].tolist(),
                            range=label_chart_df["Color"].tolist(),
                        ),
                        legend=None,
                    ),
                    tooltip=["sector", "Label", "Count"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart, use_container_width=True)

    st.write("Sektör bazında en yüksek skorlu ticker'lar")
    st.dataframe(format_top_tickers_table(sector_breakdown), use_container_width=True, hide_index=True)


def format_sector_summary_table(sector_breakdown: pd.DataFrame) -> pd.DataFrame:
    table = sector_breakdown.copy()
    rename = {
        "sector": "Sektör",
        "ticker_count": "Ticker Sayısı",
        "scored_ticker_count": "Skorlanan",
        "candidate_count": "Aday",
        "watchlist_count": "İzleme",
        "avoid_count": "Kaçın",
        "insufficient_data_count": "Yetersiz Veri",
        "average_final_score": "Ort. Final Skor",
        "median_final_score": "Medyan Final Skor",
        "warning_count_total": "Uyarılar",
        "data_quality_warning_count": "Veri Kalitesi Uyarıları",
    }
    columns = [column for column in rename if column in table.columns]
    out = table[columns].rename(columns=rename)
    for column in ("Ort. Final Skor", "Medyan Final Skor"):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").round(2)
    return out


def label_distribution_by_sector(sector_breakdown: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for _, row in sector_breakdown.iterrows():
        sector = row["sector"]
        for label in LABEL_ORDER:
            column = {
                "Candidate": "candidate_count",
                "Watchlist": "watchlist_count",
                "Avoid": "avoid_count",
                "Insufficient Data": "insufficient_data_count",
            }[label]
            rows.append(
                {
                    "sector": sector,
                    "Label": display_label(label),
                    "Count": int(row.get(column, 0) or 0),
                    "Color": LABEL_COLORS[label],
                }
            )
    return pd.DataFrame(rows)


def format_top_tickers_table(sector_breakdown: pd.DataFrame) -> pd.DataFrame:
    table = sector_breakdown[["sector", "top_tickers_by_score", "scored_ticker_count"]].copy()
    return table.rename(
        columns={
            "sector": "Sektör",
            "top_tickers_by_score": "Skora Göre Üst Ticker'lar",
            "scored_ticker_count": "Skorlanan",
        }
    )
