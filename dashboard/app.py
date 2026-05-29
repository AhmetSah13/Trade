from __future__ import annotations

import argparse
from pathlib import Path

import streamlit as st

from dashboard.loaders import MISSING_OUTPUT_MESSAGE, load_dashboard_config, load_dashboard_data
from dashboard.views.benchmark import render_benchmark_context
from dashboard.views.data_quality import render_data_quality
from dashboard.views.label_changes import render_label_changes
from dashboard.views.model_metadata import render_model_metadata
from dashboard.views.score_history import render_score_history
from dashboard.views.scores_table import render_scores_table
from dashboard.views.forward_shadow import render_forward_shadow
from dashboard.views.fundamentals import render_fundamentals
from dashboard.views.universe_snapshot import render_universe_snapshot
from dashboard.views.label_forward_summary import render_label_forward_summary
from dashboard.views.sector_breakdown import render_sector_breakdown
from dashboard.views.summary import render_label_distribution, render_summary
from dashboard.views.ticker_detail import render_ticker_detail


def main() -> None:
    args = _parse_args()
    config = load_dashboard_config(args.config)
    st.set_page_config(page_title=config.page_title, layout="wide")
    st.title(config.page_title)

    result = load_dashboard_data(config)
    if not result.ok or result.data is None:
        st.warning(result.message or MISSING_OUTPUT_MESSAGE)
        if result.missing_files:
            st.write("Missing files")
            st.write([str(path) for path in result.missing_files])
        return

    data = result.data
    render_summary(st, data.scores, data.data_quality, data.explanations)
    render_label_distribution(st, data.scores)
    render_sector_breakdown(st, data.sector_breakdown)
    render_model_metadata(st, data.model_metadata)
    left, right = st.columns(2)
    with left:
        render_benchmark_context(st, data.benchmark_context)
    with right:
        render_data_quality(st, data.data_quality)
    selected_ticker = render_scores_table(st, data.scores)
    render_ticker_detail(st, selected_ticker, data.scores, data.explanations, data.benchmark_context)
    render_score_history(st, selected_ticker, data.score_history)
    render_label_changes(st, selected_ticker, data.label_changes)
    render_forward_shadow(st, data.forward_shadow_registry, data.forward_shadow_outcomes, selected_ticker)
    render_label_forward_summary(st, data.label_forward_summary)
    render_fundamentals(st, data.fundamental_snapshot, data.fundamental_coverage, selected_ticker)
    render_universe_snapshot(st, data.universe_snapshot, data.point_in_time_report)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only scoring dashboard.")
    parser.add_argument("--config", default="configs/scoring_dashboard.yaml")
    return parser.parse_args()


if __name__ == "__main__":
    main()
