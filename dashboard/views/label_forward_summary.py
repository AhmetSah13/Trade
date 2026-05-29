from __future__ import annotations

import altair as alt
import pandas as pd

NO_COMPLETED_MESSAGE = (
    "No completed forward observations yet. Future market data is required before "
    "label-level observation summaries can be calculated."
)
PENDING_ONLY_MESSAGE = (
    "Forward tracking records exist, but their horizons have not completed yet."
)
UNAVAILABLE_MESSAGE = (
    "Label outcome summary is not available yet. Run the scoring export to create "
    "forward observation records."
)


def render_label_forward_summary(st, summary: pd.DataFrame | None) -> None:
    st.subheader("Label Forward Observations")
    st.caption(
        "Read-only label outcome summary from completed and pending forward observation records. "
        "This panel does not place orders or produce investment decisions."
    )
    if summary is None or summary.empty:
        st.caption(UNAVAILABLE_MESSAGE)
        return

    frame = summary.copy()
    totals = observation_totals(frame)
    cols = st.columns(4)
    cols[0].metric("Completed observations", totals["completed_count"])
    cols[1].metric("Pending observations", totals["pending_count"])
    cols[2].metric("Missing data observations", totals["missing_data_count"])
    cols[3].metric("Insufficient data observations", totals["insufficient_data_count"])

    completed_total = totals["completed_count"]
    pending_total = totals["pending_count"]
    if completed_total == 0 and pending_total > 0:
        st.info(PENDING_ONLY_MESSAGE)
    elif completed_total == 0:
        st.info(NO_COMPLETED_MESSAGE)
        _render_status_table(st, frame)
        _render_sample_notes(st, frame)
        return

    st.write("Label × horizon observation summary")
    st.dataframe(format_summary_table(frame), use_container_width=True, hide_index=True)

    chart_df = chart_data(frame)
    if not chart_df.empty:
        st.write("Average forward observation vs benchmark-relative observation")
        chart = (
            alt.Chart(chart_df)
            .transform_fold(
                ["average_forward_return", "average_excess_forward_return"],
                as_=["metric", "value"],
            )
            .mark_bar()
            .encode(
                x=alt.X("label_horizon:N", title="Label × horizon (days)"),
                y=alt.Y("value:Q", title="Average observation"),
                color=alt.Color(
                    "metric:N",
                    title="Metric",
                    scale=alt.Scale(
                        domain=["average_forward_return", "average_excess_forward_return"],
                        range=["#4C78A8", "#72B7B2"],
                    ),
                    legend=alt.Legend(
                        labelExpr=(
                            "datum.value == 'average_forward_return' ? "
                            "'Average forward observation' : "
                            "'Average benchmark-relative observation'"
                        ),
                    ),
                ),
                xOffset="metric:N",
                tooltip=[
                    alt.Tooltip("label_at_run:N", title="Label at run"),
                    alt.Tooltip("horizon_days:O", title="Horizon (days)"),
                    alt.Tooltip("metric:N", title="Metric"),
                    alt.Tooltip("value:Q", title="Average", format=".4f"),
                    alt.Tooltip("completed_count:Q", title="Completed sample size"),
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
    table["label_horizon"] = (
        table["label_at_run"].astype(str) + " / " + table["horizon_days"].astype(str) + "d"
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
            "label_at_run": "Label at run",
            "horizon_days": "Horizon (days)",
            "total_observations": "Total observations",
            "completed_count": "Completed",
            "pending_count": "Pending",
            "missing_data_count": "Missing data",
            "insufficient_data_count": "Insufficient data",
            "average_forward_return": "Avg forward observation",
            "average_excess_forward_return": "Avg benchmark-relative observation",
            "positive_forward_observation_rate": "Positive forward observation rate",
            "positive_excess_observation_rate": "Positive excess observation rate",
            "sample_note": "Sample note",
        }
    )
    numeric_cols = [
        "Avg forward observation",
        "Avg benchmark-relative observation",
        "Positive forward observation rate",
        "Positive excess observation rate",
    ]
    for column in numeric_cols:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").round(4)
    return out


def chart_data(summary: pd.DataFrame) -> pd.DataFrame:
    frame = summary.copy()
    frame = frame[frame["completed_count"].fillna(0) > 0]
    if frame.empty:
        return pd.DataFrame()
    frame["label_horizon"] = (
        frame["label_at_run"].astype(str) + " / " + frame["horizon_days"].astype(str) + "d"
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
    st.write("Sample notes")
    for note in notes:
        st.caption(note)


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
    st.write("Observation counts by label and horizon")
    st.dataframe(status, use_container_width=True, hide_index=True)
