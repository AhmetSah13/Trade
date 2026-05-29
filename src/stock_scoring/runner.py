from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .benchmark_context import build_benchmark_context
from .config import ScoringConfig, load_config
from .data_quality import build_data_quality_report
from .explainability import build_explanations
from .export import export_outputs
from .factors import build_factor_table
from .label_engine import add_labels
from .market_data_loader import load_benchmark_data, load_market_data
from .model_metadata import build_model_metadata
from .normalizer import add_normalized_factor_scores
from .scoring_engine import calculate_final_scores
from .universe_loader import load_universe


def run(config_path: str | Path) -> dict:
    config = load_config(config_path)
    return run_with_config(config)


def run_with_config(config: ScoringConfig) -> dict:
    run_date = datetime.now(timezone.utc).date().isoformat()
    tickers = load_universe(config.ticker_file, config.data_dir)
    benchmark_df = load_benchmark_data(config.benchmark, config.benchmark_dir)
    benchmark_context = build_benchmark_context(config.benchmark, benchmark_df, config.stale_after_days)
    market_data = load_market_data(tickers, config.data_dir)
    factor_df = build_factor_table(market_data, benchmark_df, config)
    normalized_df = add_normalized_factor_scores(factor_df)
    scored_df = calculate_final_scores(normalized_df, config, benchmark_context)
    scored_df = add_labels(scored_df, config)
    scored_df["run_date"] = run_date
    scored_df["universe"] = config.universe
    scored_df["universe_display_name"] = config.universe_display_name or config.universe
    scored_df["universe_note"] = config.universe_note
    scored_df["benchmark"] = config.benchmark
    scored_df["warning_count"] = scored_df["data_warnings"].apply(lambda warnings: len(warnings or []))
    explanations = build_explanations(scored_df, config, benchmark_context, run_date)
    data_quality_report = build_data_quality_report(
        config.universe,
        config.universe_display_name or config.universe,
        config.universe_note,
        len(tickers),
        scored_df,
        benchmark_context,
    )
    model_metadata = build_model_metadata(config, run_date)
    paths = export_outputs(
        config.output_dir,
        scored_df,
        explanations,
        benchmark_context,
        data_quality_report,
        model_metadata,
        config,
        market_data,
        benchmark_df,
        universe_tickers=tickers,
    )
    return {
        "status": "SUCCESS",
        "read_only_scope": "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE",
        "ticker_count": len(tickers),
        "output_files": {name: str(path) for name, path in paths.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only stock scoring MVP exporter.")
    parser.add_argument("--config", required=True, help="Path to stock scoring YAML config.")
    args = parser.parse_args()
    result = run(args.config)
    print(result)


if __name__ == "__main__":
    main()
