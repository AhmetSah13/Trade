from __future__ import annotations

import altair as alt
import pandas as pd

from dashboard.views.summary import LABEL_COLORS, LABEL_ORDER

SECTOR_UNAVAILABLE_MESSAGE = (
    "Sector breakdown is not available yet. Run the scoring export after configuring ticker sector mapping."
)


def render_sector_breakdown(st, sector_breakdown: pd.DataFrame | None) -> None:
    st.subheader("Sector Breakdown")
    if sector_breakdown is None or sector_breakdown.empty:
        st.caption(SECTOR_UNAVAILABLE_MESSAGE)
        return

    unknown_count = int((sector_breakdown["sector"].astype(str) == "Unknown").sum())
    unknown_tickers = int(sector_breakdown.loc[sector_breakdown["sector"] == "Unknown", "ticker_count"].sum())
    if unknown_count > 0:
        st.warning(
            f"{unknown_tickers} ticker(s) are grouped under Unknown because sector mapping was not found "
            "in ticker_categories.csv."
        )

    summary = format_sector_summary_table(sector_breakdown)
    st.write("Sector summary")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.write("Average final score by sector")
        chart_df = sector_breakdown.dropna(subset=["average_final_score"]).copy()
        if chart_df.empty:
            st.caption("Average final score is not available by sector.")
        else:
            chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("sector:N", sort="-y", title="Sector"),
                    y=alt.Y("average_final_score:Q", title="Average Final Score"),
                    tooltip=["sector", "average_final_score", "scored_ticker_count"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart, use_container_width=True)

    with right:
        st.write("Label distribution by sector")
        label_chart_df = label_distribution_by_sector(sector_breakdown)
        if label_chart_df.empty:
            st.caption("Label distribution by sector is not available.")
        else:
            chart = (
                alt.Chart(label_chart_df)
                .mark_bar()
                .encode(
                    x=alt.X("sector:N", title="Sector"),
                    y=alt.Y("Count:Q", title="Count"),
                    color=alt.Color(
                        "Label:N",
                        scale=alt.Scale(domain=LABEL_ORDER, range=[LABEL_COLORS[label] for label in LABEL_ORDER]),
                    ),
                    tooltip=["sector", "Label", "Count"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart, use_container_width=True)

    st.write("Top tickers by sector")
    st.dataframe(format_top_tickers_table(sector_breakdown), use_container_width=True, hide_index=True)


def format_sector_summary_table(sector_breakdown: pd.DataFrame) -> pd.DataFrame:
    table = sector_breakdown.copy()
    rename = {
        "sector": "Sector",
        "ticker_count": "Ticker Count",
        "scored_ticker_count": "Scored",
        "candidate_count": "Candidate",
        "watchlist_count": "Watchlist",
        "avoid_count": "Avoid",
        "insufficient_data_count": "Insufficient Data",
        "average_final_score": "Avg Final Score",
        "median_final_score": "Median Final Score",
        "warning_count_total": "Warnings",
        "data_quality_warning_count": "Data Quality Warnings",
    }
    columns = [column for column in rename if column in table.columns]
    out = table[columns].rename(columns=rename)
    for column in ("Avg Final Score", "Median Final Score"):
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
            rows.append({"sector": sector, "Label": label, "Count": int(row.get(column, 0) or 0)})
    return pd.DataFrame(rows)


def format_top_tickers_table(sector_breakdown: pd.DataFrame) -> pd.DataFrame:
    table = sector_breakdown[["sector", "top_tickers_by_score", "scored_ticker_count"]].copy()
    table = table.rename(
        columns={
            "sector": "Sector",
            "top_tickers_by_score": "Top Tickers By Score",
            "scored_ticker_count": "Scored",
        }
    )
    return table
