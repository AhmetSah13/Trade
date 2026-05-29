from __future__ import annotations

import altair as alt
import pandas as pd

UNAVAILABLE_MESSAGE = (
    "Forward shadow tracking is not available yet. Run the scoring export to create tracking records."
)


def render_forward_shadow(
    st,
    registry: pd.DataFrame | None,
    outcomes: pd.DataFrame | None,
    selected_ticker: str | None,
) -> None:
    st.subheader("Forward Shadow Tracking")
    st.caption(
        "Read-only forward observation records for model classifications. "
        "These rows are not orders, positions, or investment advice."
    )
    if registry is None or registry.empty:
        st.caption(UNAVAILABLE_MESSAGE)
        return

    outcome_df = outcomes.copy() if outcomes is not None else pd.DataFrame()
    summary = tracking_summary(registry, outcome_df)
    cols = st.columns(4)
    cols[0].metric("Registry records", summary["registry_count"])
    cols[1].metric("Pending observations", summary["pending_count"])
    cols[2].metric("Completed observations", summary["completed_count"])
    cols[3].metric("Missing data observations", summary["missing_data_count"])

    if not outcome_df.empty:
        st.write("Observation status by horizon (trading days)")
        horizon_chart = (
            alt.Chart(outcome_status_by_horizon(outcome_df))
            .mark_bar()
            .encode(
                x=alt.X("horizon_days:O", title="Horizon (days)"),
                y=alt.Y("Count:Q", title="Count"),
                color=alt.Color("outcome_status:N", title="Status"),
                tooltip=["horizon_days", "outcome_status", "Count"],
            )
            .properties(height=220)
        )
        st.altair_chart(horizon_chart, use_container_width=True)

    st.write("Latest tracking records")
    st.dataframe(format_registry_table(registry), use_container_width=True, hide_index=True)

    if selected_ticker:
        st.write(f"Raw forward observations for {selected_ticker}")
        ticker_outcomes = prepare_ticker_outcomes(outcome_df, selected_ticker)
        if ticker_outcomes.empty:
            st.caption("No forward observation rows are available for the selected ticker yet.")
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
    return grouped


def format_registry_table(registry: pd.DataFrame) -> pd.DataFrame:
    table = registry.sort_values(["run_date", "ticker"], ascending=[False, True]).head(25).copy()
    rename = {
        "run_date": "Run Date",
        "ticker": "Ticker",
        "label": "Label",
        "rank": "Rank",
        "final_score": "Final Score",
        "tracking_status": "Tracking Status",
        "data_quality_status": "Data Quality",
        "warning_count": "Warnings",
    }
    columns = [column for column in rename if column in table.columns]
    out = table[columns].rename(columns=rename)
    if "Final Score" in out.columns:
        out["Final Score"] = pd.to_numeric(out["Final Score"], errors="coerce").round(2)
    return out


def prepare_ticker_outcomes(outcomes: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if outcomes.empty:
        return outcomes
    return outcomes[outcomes["ticker"].astype(str) == str(ticker)].copy()


def format_outcomes_table(outcomes: pd.DataFrame) -> pd.DataFrame:
    table = outcomes.sort_values(["run_date", "horizon_days"], ascending=[False, True]).copy()
    rename = {
        "run_date": "Run Date",
        "horizon_days": "Horizon (days)",
        "entry_date": "Entry Date",
        "outcome_date": "Observation Date",
        "forward_return": "Forward Return",
        "benchmark_forward_return": "Benchmark Forward Return",
        "excess_forward_return": "Excess Forward Return",
        "outcome_status": "Observation Status",
        "label_at_run": "Label At Run",
    }
    columns = [column for column in rename if column in table.columns]
    out = table[columns].rename(columns=rename)
    for column in ("Forward Return", "Benchmark Forward Return", "Excess Forward Return"):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").round(6)
    return out
