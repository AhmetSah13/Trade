from __future__ import annotations

import argparse

import streamlit as st

from dashboard.loaders import MISSING_OUTPUT_MESSAGE, load_dashboard_config, load_dashboard_data
from dashboard.ui_labels import DASHBOARD_TABS
from dashboard.views.benchmark import render_benchmark_context
from dashboard.views.data_quality import render_data_quality
from dashboard.views.label_changes import render_label_changes
from dashboard.views.model_metadata import render_model_metadata_summary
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
            st.write("Eksik dosyalar")
            st.write([str(path) for path in result.missing_files])
        return

    data = result.data
    tab_overview, tab_scores, tab_integrity, tab_observations = st.tabs(DASHBOARD_TABS)

    with tab_overview:
        render_summary(st, data.scores, data.data_quality, data.explanations)
        render_label_distribution(st, data.scores)
        render_model_metadata_summary(st, data.model_metadata)
        render_benchmark_context(st, data.benchmark_context, summary=True)

    with tab_scores:
        selected_ticker = render_scores_table(st, data.scores)
        if selected_ticker:
            st.session_state["selected_ticker"] = selected_ticker
        active_ticker = selected_ticker or st.session_state.get("selected_ticker")
        render_ticker_detail(st, active_ticker, data.scores, data.explanations, data.benchmark_context)
        render_score_history(st, active_ticker, data.score_history)
        render_label_changes(st, active_ticker, data.label_changes)

    with tab_integrity:
        render_data_quality(st, data.data_quality)
        render_sector_breakdown(st, data.sector_breakdown)
        active_ticker = st.session_state.get("selected_ticker")
        render_fundamentals(st, data.fundamental_snapshot, data.fundamental_coverage, active_ticker)
        render_universe_snapshot(st, data.universe_snapshot, data.point_in_time_report)

    with tab_observations:
        active_ticker = st.session_state.get("selected_ticker")
        render_forward_shadow(st, data.forward_shadow_registry, data.forward_shadow_outcomes, active_ticker)
        render_label_forward_summary(st, data.label_forward_summary)
        st.caption(
            "İleri dönem gözlemleri yalnızca kayıt ve şeffaflık amaçlıdır; "
            "Skorlar sekmesinde bir ticker seçerseniz ilgili ham gözlem satırları burada görüntülenir."
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Salt okunur scoring dashboard.")
    parser.add_argument("--config", default="configs/scoring_dashboard.yaml")
    return parser.parse_args()


if __name__ == "__main__":
    main()
