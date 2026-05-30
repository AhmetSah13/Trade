from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import ScoringConfig
from .label_changes import append_label_changes
from .score_history import append_score_history
from .forward_shadow import update_forward_shadow_tracking
from .fundamentals import update_fundamental_exports
from .label_forward_summary import update_label_forward_summary
from .decision_gate_review import update_decision_gate_review
from .paper_readiness_review import update_paper_readiness_review
from .extended_oos_validation import update_extended_oos_validation
from .historical_membership_batch import update_historical_membership_batch
from .historical_membership_curation import update_historical_membership_curation
from .historical_membership_work_queue import update_historical_membership_work_queue
from .kap_event_ingestion import update_kap_event_research
from .manual_dry_run_design import update_manual_dry_run_design
from .risk_controlled_portfolio_validation import update_risk_controlled_portfolio_validation
from .ranking_portfolio_simulation import update_ranking_portfolio_simulation
from .ranking_robustness import update_ranking_robustness
from .ranking_strategy_validation import update_ranking_strategy_validation
from .score_diagnostics import update_score_diagnostics
from .historical_score_replay import update_historical_score_replay
from .score_return_validation import update_score_return_validation
from .sector_breakdown import build_sector_breakdown, load_ticker_sector_map, write_sector_breakdown
from .universe_snapshot import update_universe_tracking_exports

SCORE_COLUMNS = [
    "run_date",
    "universe",
    "universe_display_name",
    "universe_note",
    "benchmark",
    "ticker",
    "final_score",
    "rank",
    "label",
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
    "benchmark_context_flag",
    "data_quality_status",
    "warning_count",
]


def export_outputs(
    output_dir: Path,
    scores_df: pd.DataFrame,
    explanations: dict,
    benchmark_context: dict,
    data_quality_report: dict,
    model_metadata: dict,
    config: ScoringConfig | None = None,
    market_data: dict[str, pd.DataFrame] | None = None,
    benchmark_df: pd.DataFrame | None = None,
    universe_tickers: list[str] | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "stock_scores_latest.csv"
    explanations_path = output_dir / "stock_score_explanations_latest.json"
    benchmark_path = output_dir / "benchmark_context.json"
    quality_path = output_dir / "data_quality_report.json"
    metadata_path = output_dir / "model_metadata.json"
    history_path = output_dir / "score_history.csv"
    label_changes_path = output_dir / "label_changes.csv"

    out_scores = scores_df.copy()
    out_scores["rank"] = out_scores["rank"].astype("Int64")
    out_scores[SCORE_COLUMNS].to_csv(scores_path, index=False)
    explanations_path.write_text(json.dumps(explanations, indent=2), encoding="utf-8")
    benchmark_path.write_text(json.dumps(benchmark_context, indent=2), encoding="utf-8")
    quality_path.write_text(json.dumps(data_quality_report, indent=2), encoding="utf-8")
    metadata_to_write = dict(model_metadata)
    universe_paths: dict[str, Path] = {}
    if config is not None:
        tickers_for_universe = universe_tickers or sorted(
            {str(value) for value in out_scores["ticker"].dropna().unique()}
        )
        universe_paths, universe_metadata_fields = update_universe_tracking_exports(
            config,
            tickers_for_universe,
            metadata_to_write,
            market_data,
            benchmark_df,
        )
        metadata_to_write.update(universe_metadata_fields)
    metadata_path.write_text(json.dumps(metadata_to_write, indent=2), encoding="utf-8")
    append_label_changes(label_changes_path, out_scores, history_path, model_metadata)
    append_score_history(history_path, out_scores, model_metadata)
    sector_breakdown_path = output_dir / "sector_breakdown.csv"
    if config is not None:
        sector_map = load_ticker_sector_map(config.ticker_categories_file)
        sector_breakdown = build_sector_breakdown(out_scores, sector_map)
        write_sector_breakdown(sector_breakdown_path, sector_breakdown)
    paths = {
        "scores": scores_path,
        "explanations": explanations_path,
        "benchmark_context": benchmark_path,
        "data_quality_report": quality_path,
        "model_metadata": metadata_path,
        "score_history": history_path,
        "label_changes": label_changes_path,
    }
    if config is not None:
        paths["sector_breakdown"] = sector_breakdown_path
    if config is not None and market_data is not None and benchmark_df is not None:
        paths.update(
            update_forward_shadow_tracking(
                config,
                out_scores,
                model_metadata,
                market_data,
                benchmark_df,
            )
        )
    if config is not None:
        generated_at = str(model_metadata.get("generated_at", ""))
        outcomes_path = output_dir / config.forward_shadow.outcomes_file
        summary_path = output_dir / config.forward_shadow.label_forward_summary_file
        paths["label_forward_summary"] = update_label_forward_summary(
            outcomes_path,
            summary_path,
            generated_at,
        )
        if market_data is not None and benchmark_df is not None:
            paths.update(
                update_score_return_validation(
                    config,
                    generated_at,
                    outcomes_path,
                    history_path,
                    market_data,
                    benchmark_df,
                )
            )
            paths.update(
                update_historical_score_replay(
                    config,
                    generated_at,
                    market_data,
                    benchmark_df,
                )
            )
            paths.update(update_score_diagnostics(config, generated_at))
            paths.update(update_ranking_strategy_validation(config, generated_at))
            paths.update(update_ranking_robustness(config, generated_at))
            paths.update(update_ranking_portfolio_simulation(config, generated_at))
            paths.update(update_risk_controlled_portfolio_validation(config, generated_at))
            paths.update(update_decision_gate_review(config, generated_at))
            paths.update(update_paper_readiness_review(config, generated_at))
            paths.update(update_extended_oos_validation(config, generated_at))
            paths.update(update_manual_dry_run_design(config, generated_at))
        if config.historical_membership_curation.enabled:
            paths.update(update_historical_membership_curation(config, generated_at))
        if config.historical_membership_work_queue.enabled:
            paths.update(update_historical_membership_work_queue(config, generated_at))
        if config.historical_membership_batch.enabled:
            paths.update(update_historical_membership_batch(config, generated_at))
        if config.kap_event_research.enabled:
            paths.update(update_kap_event_research(config.kap_event_research, output_dir, generated_at))
        paths.update(update_fundamental_exports(config, out_scores, model_metadata))
        paths.update(universe_paths)
    return paths
