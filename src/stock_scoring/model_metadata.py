from __future__ import annotations

from datetime import datetime, timezone

from .config import ScoringConfig

FACTOR_GROUP_DESCRIPTIONS = {
    "relative_momentum_score": "Compares ticker momentum with benchmark momentum over the configured windows.",
    "trend_quality_score": "Summarizes trend alignment using momentum and distance from the trend moving average.",
    "risk_volatility_score": "Scores realized volatility on a relative basis within the selected universe.",
    "liquidity_score": "Reflects price and average-volume requirements for reliable inspection.",
    "pullback_extension_score": "Describes whether the ticker is extended or balanced versus recent trend context.",
}

MODEL_LIMITATIONS = [
    "Read-only classification model for research inspection.",
    "Uses OHLCV and benchmark context only.",
    "Scores depend on local data availability and quality.",
    "Historical factor values do not prove future behavior.",
]

FORBIDDEN_ACTIONS = [
    "no orders",
    "no broker",
    "no execution",
    "no paper/live",
    "no live gate",
    "no investment advice",
]


def build_model_metadata(config: ScoringConfig, run_date: str) -> dict:
    return {
        "model_name": "stock_scoring_read_only_mvp",
        "model_version": config.model_version,
        "run_date": run_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "universe": config.universe,
        "universe_display_name": config.universe_display_name or config.universe,
        "universe_note": config.universe_note,
        "benchmark": config.benchmark,
        "output_dir": str(config.output_dir),
        "read_only_scope": "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE",
        "factor_groups": list(config.factor_weights.keys()),
        "factor_group_descriptions": FACTOR_GROUP_DESCRIPTIONS,
        "scoring_weights": config.factor_weights,
        "label_rules": {
            "Candidate": "Top-ranked classification with sufficient score, acceptable data quality, liquidity support, and no major warning.",
            "Watchlist": "Mixed or constrained classification that may include strong individual factors with offsetting constraints.",
            "Avoid": "Weak classification caused by low score, weak factor mix, limiting liquidity, or quality constraints.",
            "Insufficient Data": "Required OHLCV or factor inputs are incomplete, so a reliable score is not produced.",
        },
        "thresholds": {
            "candidate_threshold": config.candidate_threshold,
            "candidate_score_floor": config.candidate_score_floor,
            "candidate_top_percentile": config.candidate_top_percentile,
            "candidate_min_count": config.candidate_min_count,
            "avoid_threshold": config.avoid_threshold,
            "high_volatility_score_cutoff": config.high_volatility_score_cutoff,
            "min_history_days": config.min_history_days,
            "trend_window": config.trend_window,
            "stale_after_days": config.stale_after_days,
            "min_price": config.min_price,
            "min_avg_volume": config.min_avg_volume,
        },
        "normalization_method": "Cross-sectional percentile rank within the selected universe.",
        "data_requirements": {
            "input_columns": ["Date", "Open", "High", "Low", "Close", "Volume"],
            "ticker_data_dir": str(config.data_dir),
            "benchmark_data_dir": str(config.benchmark_dir),
            "ticker_file": str(config.ticker_file) if config.ticker_file else None,
        },
        "model_limitations": MODEL_LIMITATIONS,
        "forbidden_actions": FORBIDDEN_ACTIONS,
        "point_in_time_status": None,
        "survivorship_risk_status": None,
        "universe_tracking_mode": None,
    }
