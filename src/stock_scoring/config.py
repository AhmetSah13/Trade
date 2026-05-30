from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class UniverseTrackingConfig:
    enabled: bool = True
    point_in_time_mode: str = "local_snapshot"
    universe_as_of_date: str | None = None
    universe_source: str = "data/tickers_sp500.txt"
    historical_membership_file: str | None = None
    output_snapshot_file: str = "universe_snapshot.json"
    output_report_file: str = "point_in_time_report.json"


@dataclass(frozen=True)
class FundamentalDataConfig:
    enabled: bool = True
    input_file: str = "data/fundamentals.csv"
    output_snapshot_file: str = "fundamental_snapshot.csv"
    coverage_report_file: str = "fundamental_coverage_report.json"


@dataclass(frozen=True)
class HistoricalScoreReplayConfig:
    enabled: bool = False
    start_date: str | None = "2022-01-01"
    end_date: str | None = None
    frequency: str = "M"
    horizons: tuple[int, ...] = (5, 20, 60)
    top_n_values: tuple[int, ...] = (5, 10, 20)
    cost_bps_values: tuple[int, ...] = (0, 10, 25, 50)
    output_replay_scores_file: str = "historical_replay_scores.csv"
    output_validation_detail_file: str = "historical_score_return_detail.csv"
    output_validation_summary_file: str = "historical_score_return_summary.csv"
    output_topn_file: str = "historical_topn_validation.csv"
    output_report_file: str = "historical_score_replay_report.json"


@dataclass(frozen=True)
class ScoreReturnValidationConfig:
    enabled: bool = True
    horizons: tuple[int, ...] = (5, 20, 60)
    top_n_values: tuple[int, ...] = (5, 10, 20)
    cost_bps_values: tuple[int, ...] = (0, 10, 25, 50)
    output_summary_file: str = "score_return_validation_summary.csv"
    output_detail_file: str = "score_return_validation_detail.csv"
    output_topn_file: str = "topn_portfolio_validation.csv"
    output_report_file: str = "score_return_validation_report.json"


@dataclass(frozen=True)
class RiskControlledPortfolioValidationConfig:
    enabled: bool = False
    ranking_models: tuple[str, ...] = (
        "liquidity_heavy",
        "no_risk_no_pullback",
        "momentum_trend_liquidity_equal",
        "production_final_score",
    )
    horizons: tuple[int, ...] = (20, 60)
    top_n_values: tuple[int, ...] = (5, 10, 20)
    cost_bps_values: tuple[int, ...] = (25, 50)
    risk_control_rules: tuple[str, ...] = (
        "no_filter",
        "skip_negative_benchmark_60d",
        "half_exposure_negative_benchmark_60d",
        "half_exposure_high_volatility",
        "combined_regime_filter",
        "drawdown_de_risking",
        "max_40pct_same_sector",
        "max_60pct_same_sector",
        "keep_existing_if_still_top_10",
        "keep_existing_if_still_top_20",
    )
    ranking_topn_file: str = "ranking_strategy_topn.csv"
    ranking_detail_file: str = "ranking_strategy_validation_detail.csv"
    output_equity_file: str = "risk_controlled_portfolio_equity.csv"
    output_summary_file: str = "risk_controlled_portfolio_summary.csv"
    output_trades_file: str = "risk_controlled_portfolio_trades.csv"
    output_report_file: str = "risk_controlled_portfolio_report.json"


@dataclass(frozen=True)
class DecisionGateReviewConfig:
    enabled: bool = False
    output_summary_file: str = "decision_gate_summary.csv"
    output_candidate_configurations_file: str = "candidate_portfolio_configurations.csv"
    output_rejected_configurations_file: str = "rejected_configurations.csv"
    output_report_file: str = "decision_gate_report.json"


@dataclass(frozen=True)
class PaperReadinessReviewConfig:
    enabled: bool = False
    min_oos_rebalances_for_paper: int = 24
    max_acceptable_drawdown: float = -0.25
    caution_drawdown: float = -0.35
    max_single_sector_share: float = 0.50
    candidate_configurations: tuple[str, ...] = (
        "liquidity_heavy__keep_existing_if_still_top_20__60d_top5_50bps",
        "momentum_trend_liquidity_equal__keep_existing_if_still_top_10__60d_top5_50bps",
        "no_risk_no_pullback__skip_negative_benchmark_60d__60d_top5_50bps",
    )
    output_summary_file: str = "paper_readiness_summary.csv"
    output_stress_tests_file: str = "candidate_stress_test_results.csv"
    output_gate_file: str = "paper_readiness_gate.csv"
    output_report_file: str = "paper_readiness_report.json"


@dataclass(frozen=True)
class ExtendedOosValidationConfig:
    enabled: bool = False
    candidate_configurations: tuple[str, ...] = (
        "no_risk_no_pullback__skip_negative_benchmark_60d__60d_top5_50bps",
        "momentum_trend_liquidity_equal__keep_existing_if_still_top_10__60d_top5_50bps",
        "liquidity_heavy__keep_existing_if_still_top_20__60d_top5_50bps",
        "production_final_score__no_filter__60d_top5_50bps",
    )
    oos_definitions: tuple[str, ...] = (
        "oos_2025_plus",
        "oos_2024_plus",
        "oos_last_24_months",
        "rolling_year_holdout",
    )
    replay_frequencies: tuple[str, ...] = ("monthly", "biweekly", "weekly")
    additional_cost_bps_values: tuple[int, ...] = (50, 75, 100, 150)
    min_oos_rebalances_for_paper: int = 24
    max_acceptable_drawdown: float = -0.25
    caution_drawdown: float = -0.35
    output_summary_file: str = "extended_oos_summary.csv"
    output_frequency_comparison_file: str = "extended_oos_frequency_comparison.csv"
    output_candidate_results_file: str = "extended_oos_candidate_results.csv"
    output_data_quality_report_file: str = "data_expansion_quality_report.json"
    output_readiness_report_file: str = "extended_oos_readiness_report.json"


@dataclass(frozen=True)
class ManualDryRunDesignConfig:
    enabled: bool = False
    primary_candidate_configuration: str = (
        "no_risk_no_pullback__skip_negative_benchmark_60d__60d_top5_50bps"
    )
    secondary_candidate_configurations: tuple[str, ...] = (
        "momentum_trend_liquidity_equal__keep_existing_if_still_top_10__60d_top5_50bps",
        "liquidity_heavy__keep_existing_if_still_top_20__60d_top5_50bps",
    )
    horizon_days: int = 60
    top_n: int = 5
    cost_bps: int = 50
    output_plan_file: str = "manual_dry_run_plan.json"
    output_candidate_snapshot_file: str = "manual_dry_run_candidate_snapshot.csv"
    output_gate_status_file: str = "manual_dry_run_gate_status.csv"
    output_observation_template_file: str = "manual_dry_run_observation_template.csv"
    output_readiness_report_file: str = "manual_dry_run_readiness_report.json"


@dataclass(frozen=True)
class DataExpansionReviewConfig:
    enabled: bool = False
    ticker_categories_file: str = "data/ticker_categories.csv"
    universe_file: str = "data/tickers_sp500.txt"
    historical_membership_file: str = "data/historical_membership.csv"
    max_unknown_in_primary_snapshot: int = 5
    primary_observation_tickers: tuple[str, ...] = ("MU", "AMD", "INTC", "QCOM", "CSCO")
    output_sector_mapping_report_file: str = "sector_mapping_expansion_report.json"
    output_sector_quality_report_file: str = "sector_mapping_quality_report.json"
    output_pit_requirements_report_file: str = "pit_data_requirements_report.json"
    output_historical_membership_quality_report_file: str = "historical_membership_quality_report.json"
    output_pit_membership_gap_report_file: str = "pit_membership_gap_report.csv"
    output_data_readiness_gate_report_file: str = "data_readiness_gate_report.json"
    output_pit_coverage_by_replay_date_file: str = "pit_coverage_by_replay_date.csv"
    output_pit_ticker_membership_coverage_file: str = "pit_ticker_membership_coverage.csv"
    output_pit_membership_validation_issues_file: str = "pit_membership_validation_issues.csv"
    output_pit_readiness_report_file: str = "pit_readiness_report.json"


@dataclass(frozen=True)
class HistoricalMembershipCurationConfig:
    enabled: bool = False
    template_file: str = "data/historical_membership.template.csv"
    staging_file: str = "data/historical_membership.staging.csv"
    production_file: str = "data/historical_membership.csv"
    source_registry_template_file: str = "data/historical_membership_sources.template.csv"
    verification_log_template_file: str = "data/historical_membership_verification_log.template.csv"
    source_registry_file: str = "data/historical_membership_sources.csv"
    verification_log_file: str = "data/historical_membership_verification_log.csv"
    output_curation_report_file: str = "historical_membership_curation_report.json"
    output_staging_issues_file: str = "historical_membership_staging_issues.csv"
    output_source_audit_file: str = "historical_membership_source_audit.csv"


@dataclass(frozen=True)
class HistoricalMembershipWorkQueueConfig:
    enabled: bool = False
    universe_file: str = "data/tickers_sp500.txt"
    ticker_categories_file: str = "data/ticker_categories.csv"
    staging_file: str = "data/historical_membership.staging.csv"
    production_file: str = "data/historical_membership.csv"
    source_registry_file: str = "data/historical_membership_sources.csv"
    verification_log_file: str = "data/historical_membership_verification_log.csv"
    replay_scores_file: str = "historical_replay_scores.csv"
    manual_dry_run_snapshot_file: str = "manual_dry_run_candidate_snapshot.csv"
    output_collection_queue_file: str = "historical_membership_collection_queue.csv"
    output_source_review_queue_file: str = "historical_membership_source_review_queue.csv"
    output_staging_summary_file: str = "historical_membership_staging_validation_summary.csv"
    output_report_file: str = "historical_membership_work_queue_report.json"


@dataclass(frozen=True)
class HistoricalMembershipBatchConfig:
    enabled: bool = False
    batch_id: str = "batch1_primary_observation"
    target_tickers: tuple[str, ...] = ("MU", "AMD", "INTC", "QCOM", "CSCO")
    collection_queue_file: str = "historical_membership_collection_queue.csv"
    output_required_records_file: str = "historical_membership_batch1_required_records.csv"
    output_verification_checklist_file: str = "historical_membership_batch1_verification_checklist.csv"
    output_plan_file: str = "historical_membership_batch1_plan.json"
    staging_template_file: str = "data/historical_membership.staging.batch1.template.csv"
    source_registry_template_file: str = "data/historical_membership_sources.batch1.template.csv"
    verification_log_template_file: str = "data/historical_membership_verification_log.batch1.template.csv"
    collection_doc_file: str = "docs/HISTORICAL_MEMBERSHIP_BATCH1_COLLECTION.md"


@dataclass(frozen=True)
class KapEventResearchConfig:
    enabled: bool = False
    output_dir: Path = Path("outputs/scoring")
    manual_events_file: str = "data/kap_events.manual.csv"
    label_cache_file: str = "kap_event_label_cache.csv"
    raw_cache_dir: str = "data/kap_raw_cache"
    market_data_dir: str = "data/market_data/bist"
    benchmark_file: str = "data/market_data/bist/XU100.csv"
    benchmark: str = "XU100"
    horizons: tuple[int, ...] = (1, 5, 20, 60)
    min_events_for_watch: int = 20
    min_events_for_evidence: int = 50
    require_explicit_provenance: bool = True
    output_events_file: str = "kap_events_normalized.csv"
    output_labels_file: str = "kap_event_labels.csv"
    output_study_file: str = "kap_event_study.csv"
    output_type_summary_file: str = "kap_event_type_summary.csv"
    output_decision_gate_file: str = "kap_event_decision_gate.json"
    output_readiness_report_file: str = "kap_real_data_readiness_report.json"


@dataclass(frozen=True)
class RankingPortfolioSimulationConfig:
    enabled: bool = False
    ranking_models: tuple[str, ...] = (
        "production_final_score",
        "liquidity_heavy",
        "no_risk_no_pullback",
        "momentum_trend_liquidity_equal",
    )
    horizons: tuple[int, ...] = (20, 60)
    top_n_values: tuple[int, ...] = (5, 10, 20)
    cost_bps_values: tuple[int, ...] = (0, 25, 50)
    oos_split_date: str = "2025-01-01"
    ranking_topn_file: str = "ranking_strategy_topn.csv"
    ranking_detail_file: str = "ranking_strategy_validation_detail.csv"
    output_equity_file: str = "ranking_portfolio_equity.csv"
    output_trades_file: str = "ranking_portfolio_trades.csv"
    output_summary_file: str = "ranking_portfolio_summary.csv"
    output_report_file: str = "ranking_portfolio_report.json"


@dataclass(frozen=True)
class RankingRobustnessConfig:
    enabled: bool = False
    priority_models: tuple[str, ...] = (
        "liquidity_heavy",
        "no_risk_no_pullback",
        "momentum_trend_liquidity_equal",
        "production_final_score",
    )
    horizons: tuple[int, ...] = (5, 20, 60)
    top_n_values: tuple[int, ...] = (5, 10, 20)
    cost_bps_values: tuple[int, ...] = (0, 10, 25, 50)
    oos_split_date: str = "2025-01-01"
    ranking_topn_file: str = "ranking_strategy_topn.csv"
    ranking_detail_file: str = "ranking_strategy_validation_detail.csv"
    output_yearly_file: str = "ranking_robustness_yearly.csv"
    output_oos_file: str = "ranking_robustness_oos.csv"
    output_regime_file: str = "ranking_robustness_regime.csv"
    output_sector_file: str = "ranking_robustness_sector.csv"
    output_report_file: str = "ranking_robustness_report.json"


@dataclass(frozen=True)
class RankingStrategyValidationConfig:
    enabled: bool = False
    horizons: tuple[int, ...] = (5, 20, 60)
    top_n_values: tuple[int, ...] = (5, 10, 20)
    cost_bps_values: tuple[int, ...] = (0, 10, 25, 50)
    ranking_models: tuple[str, ...] = (
        "production_final_score",
        "momentum_trend_equal",
        "momentum_trend_liquidity_equal",
        "no_risk_no_pullback",
        "liquidity_heavy",
        "trend_momentum_heavy",
        "inverse_risk_test",
        "no_pullback_test",
    )
    replay_scores_file: str = "historical_replay_scores.csv"
    detail_file: str = "historical_score_return_detail.csv"
    output_detail_file: str = "ranking_strategy_validation_detail.csv"
    output_summary_file: str = "ranking_strategy_validation_summary.csv"
    output_topn_file: str = "ranking_strategy_topn.csv"
    output_report_file: str = "ranking_strategy_report.json"


@dataclass(frozen=True)
class ScoreDiagnosticsConfig:
    enabled: bool = False
    replay_scores_file: str = "historical_replay_scores.csv"
    detail_file: str = "historical_score_return_detail.csv"
    topn_file: str = "historical_topn_validation.csv"
    replay_report_file: str = "historical_score_replay_report.json"
    output_factor_file: str = "factor_return_diagnostics.csv"
    output_label_file: str = "label_failure_diagnostics.csv"
    output_horizon_file: str = "horizon_diagnostics.csv"
    output_report_file: str = "score_diagnostics_report.json"


@dataclass(frozen=True)
class ForwardShadowConfig:
    enabled: bool = True
    horizons: tuple[int, ...] = (5, 20, 60)
    registry_file: str = "forward_shadow_registry.csv"
    outcomes_file: str = "forward_shadow_outcomes.csv"
    label_forward_summary_file: str = "label_forward_summary.csv"


DEFAULT_UNIVERSE_NOTES = {
    "sp500": "Configured as sp500; scored tickers reflect the currently available local market-data subset.",
    "nasdaq100": "Configured as nasdaq100; scored tickers reflect the currently available local market-data subset.",
}


@dataclass(frozen=True)
class ScoringConfig:
    universe: str
    benchmark: str
    ticker_file: Path | None
    data_dir: Path
    benchmark_dir: Path
    output_dir: Path
    ticker_categories_file: Path = Path("data/ticker_categories.csv")
    model_version: str = "stock_scoring_mvp_v1"
    min_history_days: int = 120
    trend_window: int = 100
    stale_after_days: int = 3
    min_price: float = 5.0
    min_avg_volume: float = 200_000.0
    universe_display_name: str | None = None
    universe_note: str | None = None
    candidate_threshold: float = 70.0
    candidate_score_floor: float = 65.0
    candidate_top_percentile: float = 0.15
    candidate_min_count: int = 5
    avoid_threshold: float = 35.0
    high_volatility_score_cutoff: float = 35.0
    factor_weights: dict[str, float] = field(
        default_factory=lambda: {
            "relative_momentum_score": 0.30,
            "trend_quality_score": 0.25,
            "risk_volatility_score": 0.20,
            "liquidity_score": 0.15,
            "pullback_extension_score": 0.10,
        }
    )
    forward_shadow: ForwardShadowConfig = field(default_factory=ForwardShadowConfig)
    fundamental_data: FundamentalDataConfig = field(default_factory=FundamentalDataConfig)
    universe_tracking: UniverseTrackingConfig = field(default_factory=UniverseTrackingConfig)
    score_return_validation: ScoreReturnValidationConfig = field(default_factory=ScoreReturnValidationConfig)
    historical_score_replay: HistoricalScoreReplayConfig = field(default_factory=HistoricalScoreReplayConfig)
    score_diagnostics: ScoreDiagnosticsConfig = field(default_factory=ScoreDiagnosticsConfig)
    ranking_strategy_validation: RankingStrategyValidationConfig = field(
        default_factory=RankingStrategyValidationConfig
    )
    ranking_robustness: RankingRobustnessConfig = field(default_factory=RankingRobustnessConfig)
    ranking_portfolio_simulation: RankingPortfolioSimulationConfig = field(
        default_factory=RankingPortfolioSimulationConfig
    )
    risk_controlled_portfolio_validation: RiskControlledPortfolioValidationConfig = field(
        default_factory=RiskControlledPortfolioValidationConfig
    )
    decision_gate_review: DecisionGateReviewConfig = field(default_factory=DecisionGateReviewConfig)
    paper_readiness_review: PaperReadinessReviewConfig = field(default_factory=PaperReadinessReviewConfig)
    extended_oos_validation: ExtendedOosValidationConfig = field(default_factory=ExtendedOosValidationConfig)
    manual_dry_run_design: ManualDryRunDesignConfig = field(default_factory=ManualDryRunDesignConfig)
    data_expansion_review: DataExpansionReviewConfig = field(default_factory=DataExpansionReviewConfig)
    historical_membership_curation: HistoricalMembershipCurationConfig = field(
        default_factory=HistoricalMembershipCurationConfig
    )
    historical_membership_work_queue: HistoricalMembershipWorkQueueConfig = field(
        default_factory=HistoricalMembershipWorkQueueConfig
    )
    historical_membership_batch: HistoricalMembershipBatchConfig = field(
        default_factory=HistoricalMembershipBatchConfig
    )
    kap_event_research: KapEventResearchConfig = field(default_factory=KapEventResearchConfig)


def load_config(path: str | Path) -> ScoringConfig:
    config_path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    weights = raw.get("factor_weights") or {}
    default_weights = ScoringConfig(
        universe=str(raw.get("universe", "sp500")),
        benchmark=str(raw.get("benchmark", "SPY")),
        ticker_file=None,
        data_dir=Path("."),
        benchmark_dir=Path("."),
        output_dir=Path("."),
    ).factor_weights
    default_weights.update({str(k): float(v) for k, v in weights.items()})

    ticker_file_value = raw.get("ticker_file")
    forward_shadow_raw = raw.get("forward_shadow") or {}
    horizons_raw = forward_shadow_raw.get("horizons", [5, 20, 60])
    forward_shadow = ForwardShadowConfig(
        enabled=bool(forward_shadow_raw.get("enabled", True)),
        horizons=tuple(int(value) for value in horizons_raw),
        registry_file=str(forward_shadow_raw.get("registry_file", "forward_shadow_registry.csv")),
        outcomes_file=str(forward_shadow_raw.get("outcomes_file", "forward_shadow_outcomes.csv")),
        label_forward_summary_file=str(
            forward_shadow_raw.get("label_forward_summary_file", "label_forward_summary.csv")
        ),
    )
    fundamental_raw = raw.get("fundamental_data") or {}
    fundamental_data = FundamentalDataConfig(
        enabled=bool(fundamental_raw.get("enabled", True)),
        input_file=str(fundamental_raw.get("input_file", "data/fundamentals.csv")),
        output_snapshot_file=str(
            fundamental_raw.get("output_snapshot_file", "fundamental_snapshot.csv")
        ),
        coverage_report_file=str(
            fundamental_raw.get("coverage_report_file", "fundamental_coverage_report.json")
        ),
    )
    universe_tracking_raw = raw.get("universe_tracking") or {}
    validation_raw = raw.get("score_return_validation") or {}
    universe_as_of_date = universe_tracking_raw.get("universe_as_of_date")
    historical_membership_file = universe_tracking_raw.get("historical_membership_file")
    universe_tracking = UniverseTrackingConfig(
        enabled=bool(universe_tracking_raw.get("enabled", True)),
        point_in_time_mode=str(universe_tracking_raw.get("point_in_time_mode", "local_snapshot")),
        universe_as_of_date=str(universe_as_of_date) if universe_as_of_date else None,
        universe_source=str(
            universe_tracking_raw.get("universe_source", ticker_file_value or "data/tickers_sp500.txt")
        ),
        historical_membership_file=(
            str(historical_membership_file) if historical_membership_file else None
        ),
        output_snapshot_file=str(
            universe_tracking_raw.get("output_snapshot_file", "universe_snapshot.json")
        ),
        output_report_file=str(
            universe_tracking_raw.get("output_report_file", "point_in_time_report.json")
        ),
    )
    score_return_validation = ScoreReturnValidationConfig(
        enabled=bool(validation_raw.get("enabled", True)),
        horizons=tuple(int(value) for value in validation_raw.get("horizons", [5, 20, 60])),
        top_n_values=tuple(int(value) for value in validation_raw.get("top_n_values", [5, 10, 20])),
        cost_bps_values=tuple(int(value) for value in validation_raw.get("cost_bps_values", [0, 10, 25, 50])),
        output_summary_file=str(
            validation_raw.get("output_summary_file", "score_return_validation_summary.csv")
        ),
        output_detail_file=str(
            validation_raw.get("output_detail_file", "score_return_validation_detail.csv")
        ),
        output_topn_file=str(validation_raw.get("output_topn_file", "topn_portfolio_validation.csv")),
        output_report_file=str(
            validation_raw.get("output_report_file", "score_return_validation_report.json")
        ),
    )
    replay_raw = raw.get("historical_score_replay") or {}
    end_date = replay_raw.get("end_date")
    historical_score_replay = HistoricalScoreReplayConfig(
        enabled=bool(replay_raw.get("enabled", False)),
        start_date=str(replay_raw["start_date"]) if replay_raw.get("start_date") else None,
        end_date=str(end_date) if end_date else None,
        frequency=str(replay_raw.get("frequency", "M")),
        horizons=tuple(int(value) for value in replay_raw.get("horizons", [5, 20, 60])),
        top_n_values=tuple(int(value) for value in replay_raw.get("top_n_values", [5, 10, 20])),
        cost_bps_values=tuple(int(value) for value in replay_raw.get("cost_bps_values", [0, 10, 25, 50])),
        output_replay_scores_file=str(
            replay_raw.get("output_replay_scores_file", "historical_replay_scores.csv")
        ),
        output_validation_detail_file=str(
            replay_raw.get("output_validation_detail_file", "historical_score_return_detail.csv")
        ),
        output_validation_summary_file=str(
            replay_raw.get("output_validation_summary_file", "historical_score_return_summary.csv")
        ),
        output_topn_file=str(replay_raw.get("output_topn_file", "historical_topn_validation.csv")),
        output_report_file=str(
            replay_raw.get("output_report_file", "historical_score_replay_report.json")
        ),
    )
    diagnostics_raw = raw.get("score_diagnostics") or {}
    score_diagnostics = ScoreDiagnosticsConfig(
        enabled=bool(diagnostics_raw.get("enabled", False)),
        replay_scores_file=str(diagnostics_raw.get("replay_scores_file", "historical_replay_scores.csv")),
        detail_file=str(diagnostics_raw.get("detail_file", "historical_score_return_detail.csv")),
        topn_file=str(diagnostics_raw.get("topn_file", "historical_topn_validation.csv")),
        replay_report_file=str(
            diagnostics_raw.get("replay_report_file", "historical_score_replay_report.json")
        ),
        output_factor_file=str(diagnostics_raw.get("output_factor_file", "factor_return_diagnostics.csv")),
        output_label_file=str(diagnostics_raw.get("output_label_file", "label_failure_diagnostics.csv")),
        output_horizon_file=str(diagnostics_raw.get("output_horizon_file", "horizon_diagnostics.csv")),
        output_report_file=str(diagnostics_raw.get("output_report_file", "score_diagnostics_report.json")),
    )
    ranking_raw = raw.get("ranking_strategy_validation") or {}
    ranking_models_raw = ranking_raw.get("ranking_models")
    ranking_strategy_validation = RankingStrategyValidationConfig(
        enabled=bool(ranking_raw.get("enabled", False)),
        horizons=tuple(int(value) for value in ranking_raw.get("horizons", [5, 20, 60])),
        top_n_values=tuple(int(value) for value in ranking_raw.get("top_n_values", [5, 10, 20])),
        cost_bps_values=tuple(int(value) for value in ranking_raw.get("cost_bps_values", [0, 10, 25, 50])),
        ranking_models=tuple(
            str(value)
            for value in (
                ranking_models_raw
                if ranking_models_raw
                else RankingStrategyValidationConfig().ranking_models
            )
        ),
        replay_scores_file=str(ranking_raw.get("replay_scores_file", "historical_replay_scores.csv")),
        detail_file=str(ranking_raw.get("detail_file", "historical_score_return_detail.csv")),
        output_detail_file=str(
            ranking_raw.get("output_detail_file", "ranking_strategy_validation_detail.csv")
        ),
        output_summary_file=str(
            ranking_raw.get("output_summary_file", "ranking_strategy_validation_summary.csv")
        ),
        output_topn_file=str(ranking_raw.get("output_topn_file", "ranking_strategy_topn.csv")),
        output_report_file=str(ranking_raw.get("output_report_file", "ranking_strategy_report.json")),
    )
    robustness_raw = raw.get("ranking_robustness") or {}
    priority_models_raw = robustness_raw.get("priority_models")
    ranking_robustness = RankingRobustnessConfig(
        enabled=bool(robustness_raw.get("enabled", False)),
        priority_models=tuple(
            str(value)
            for value in (
                priority_models_raw
                if priority_models_raw
                else RankingRobustnessConfig().priority_models
            )
        ),
        horizons=tuple(int(value) for value in robustness_raw.get("horizons", [5, 20, 60])),
        top_n_values=tuple(int(value) for value in robustness_raw.get("top_n_values", [5, 10, 20])),
        cost_bps_values=tuple(int(value) for value in robustness_raw.get("cost_bps_values", [0, 10, 25, 50])),
        oos_split_date=str(robustness_raw.get("oos_split_date", "2025-01-01")),
        ranking_topn_file=str(robustness_raw.get("ranking_topn_file", "ranking_strategy_topn.csv")),
        ranking_detail_file=str(
            robustness_raw.get("ranking_detail_file", "ranking_strategy_validation_detail.csv")
        ),
        output_yearly_file=str(robustness_raw.get("output_yearly_file", "ranking_robustness_yearly.csv")),
        output_oos_file=str(robustness_raw.get("output_oos_file", "ranking_robustness_oos.csv")),
        output_regime_file=str(robustness_raw.get("output_regime_file", "ranking_robustness_regime.csv")),
        output_sector_file=str(robustness_raw.get("output_sector_file", "ranking_robustness_sector.csv")),
        output_report_file=str(robustness_raw.get("output_report_file", "ranking_robustness_report.json")),
    )
    portfolio_raw = raw.get("ranking_portfolio_simulation") or {}
    portfolio_models_raw = portfolio_raw.get("ranking_models")
    ranking_portfolio_simulation = RankingPortfolioSimulationConfig(
        enabled=bool(portfolio_raw.get("enabled", False)),
        ranking_models=tuple(
            str(value)
            for value in (
                portfolio_models_raw
                if portfolio_models_raw
                else RankingPortfolioSimulationConfig().ranking_models
            )
        ),
        horizons=tuple(int(value) for value in portfolio_raw.get("horizons", [20, 60])),
        top_n_values=tuple(int(value) for value in portfolio_raw.get("top_n_values", [5, 10, 20])),
        cost_bps_values=tuple(int(value) for value in portfolio_raw.get("cost_bps_values", [0, 25, 50])),
        oos_split_date=str(portfolio_raw.get("oos_split_date", "2025-01-01")),
        ranking_topn_file=str(portfolio_raw.get("ranking_topn_file", "ranking_strategy_topn.csv")),
        ranking_detail_file=str(
            portfolio_raw.get("ranking_detail_file", "ranking_strategy_validation_detail.csv")
        ),
        output_equity_file=str(portfolio_raw.get("output_equity_file", "ranking_portfolio_equity.csv")),
        output_trades_file=str(portfolio_raw.get("output_trades_file", "ranking_portfolio_trades.csv")),
        output_summary_file=str(portfolio_raw.get("output_summary_file", "ranking_portfolio_summary.csv")),
        output_report_file=str(portfolio_raw.get("output_report_file", "ranking_portfolio_report.json")),
    )
    risk_raw = raw.get("risk_controlled_portfolio_validation") or {}
    risk_models_raw = risk_raw.get("ranking_models")
    risk_rules_raw = risk_raw.get("risk_control_rules")
    risk_controlled_portfolio_validation = RiskControlledPortfolioValidationConfig(
        enabled=bool(risk_raw.get("enabled", False)),
        ranking_models=tuple(
            str(value)
            for value in (
                risk_models_raw
                if risk_models_raw
                else RiskControlledPortfolioValidationConfig().ranking_models
            )
        ),
        horizons=tuple(int(value) for value in risk_raw.get("horizons", [20, 60])),
        top_n_values=tuple(int(value) for value in risk_raw.get("top_n_values", [5, 10, 20])),
        cost_bps_values=tuple(int(value) for value in risk_raw.get("cost_bps_values", [25, 50])),
        risk_control_rules=tuple(
            str(value)
            for value in (
                risk_rules_raw
                if risk_rules_raw
                else RiskControlledPortfolioValidationConfig().risk_control_rules
            )
        ),
        ranking_topn_file=str(risk_raw.get("ranking_topn_file", "ranking_strategy_topn.csv")),
        ranking_detail_file=str(
            risk_raw.get("ranking_detail_file", "ranking_strategy_validation_detail.csv")
        ),
        output_equity_file=str(risk_raw.get("output_equity_file", "risk_controlled_portfolio_equity.csv")),
        output_summary_file=str(
            risk_raw.get("output_summary_file", "risk_controlled_portfolio_summary.csv")
        ),
        output_trades_file=str(risk_raw.get("output_trades_file", "risk_controlled_portfolio_trades.csv")),
        output_report_file=str(risk_raw.get("output_report_file", "risk_controlled_portfolio_report.json")),
    )
    gate_raw = raw.get("decision_gate_review") or {}
    decision_gate_review = DecisionGateReviewConfig(
        enabled=bool(gate_raw.get("enabled", False)),
        output_summary_file=str(gate_raw.get("output_summary_file", "decision_gate_summary.csv")),
        output_candidate_configurations_file=str(
            gate_raw.get("output_candidate_configurations_file", "candidate_portfolio_configurations.csv")
        ),
        output_rejected_configurations_file=str(
            gate_raw.get("output_rejected_configurations_file", "rejected_configurations.csv")
        ),
        output_report_file=str(gate_raw.get("output_report_file", "decision_gate_report.json")),
    )
    paper_raw = raw.get("paper_readiness_review") or {}
    candidate_configs_raw = paper_raw.get("candidate_configurations")
    paper_readiness_review = PaperReadinessReviewConfig(
        enabled=bool(paper_raw.get("enabled", False)),
        min_oos_rebalances_for_paper=int(paper_raw.get("min_oos_rebalances_for_paper", 24)),
        max_acceptable_drawdown=float(paper_raw.get("max_acceptable_drawdown", -0.25)),
        caution_drawdown=float(paper_raw.get("caution_drawdown", -0.35)),
        max_single_sector_share=float(paper_raw.get("max_single_sector_share", 0.50)),
        candidate_configurations=tuple(
            str(value)
            for value in (
                candidate_configs_raw
                if candidate_configs_raw
                else PaperReadinessReviewConfig().candidate_configurations
            )
        ),
        output_summary_file=str(paper_raw.get("output_summary_file", "paper_readiness_summary.csv")),
        output_stress_tests_file=str(
            paper_raw.get("output_stress_tests_file", "candidate_stress_test_results.csv")
        ),
        output_gate_file=str(paper_raw.get("output_gate_file", "paper_readiness_gate.csv")),
        output_report_file=str(paper_raw.get("output_report_file", "paper_readiness_report.json")),
    )
    extended_raw = raw.get("extended_oos_validation") or {}
    extended_candidates_raw = extended_raw.get("candidate_configurations")
    extended_oos_validation = ExtendedOosValidationConfig(
        enabled=bool(extended_raw.get("enabled", False)),
        candidate_configurations=tuple(
            str(value)
            for value in (
                extended_candidates_raw
                if extended_candidates_raw
                else ExtendedOosValidationConfig().candidate_configurations
            )
        ),
        oos_definitions=tuple(
            str(value)
            for value in (
                extended_raw.get("oos_definitions")
                if extended_raw.get("oos_definitions")
                else ExtendedOosValidationConfig().oos_definitions
            )
        ),
        replay_frequencies=tuple(
            str(value)
            for value in (
                extended_raw.get("replay_frequencies")
                if extended_raw.get("replay_frequencies")
                else ExtendedOosValidationConfig().replay_frequencies
            )
        ),
        additional_cost_bps_values=tuple(
            int(value)
            for value in (
                extended_raw.get("additional_cost_bps_values")
                if extended_raw.get("additional_cost_bps_values")
                else ExtendedOosValidationConfig().additional_cost_bps_values
            )
        ),
        min_oos_rebalances_for_paper=int(
            extended_raw.get("min_oos_rebalances_for_paper", 24)
        ),
        max_acceptable_drawdown=float(extended_raw.get("max_acceptable_drawdown", -0.25)),
        caution_drawdown=float(extended_raw.get("caution_drawdown", -0.35)),
        output_summary_file=str(extended_raw.get("output_summary_file", "extended_oos_summary.csv")),
        output_frequency_comparison_file=str(
            extended_raw.get("output_frequency_comparison_file", "extended_oos_frequency_comparison.csv")
        ),
        output_candidate_results_file=str(
            extended_raw.get("output_candidate_results_file", "extended_oos_candidate_results.csv")
        ),
        output_data_quality_report_file=str(
            extended_raw.get("output_data_quality_report_file", "data_expansion_quality_report.json")
        ),
        output_readiness_report_file=str(
            extended_raw.get("output_readiness_report_file", "extended_oos_readiness_report.json")
        ),
    )
    dry_run_raw = raw.get("manual_dry_run_design") or {}
    secondary_raw = dry_run_raw.get("secondary_candidate_configurations")
    manual_dry_run_design = ManualDryRunDesignConfig(
        enabled=bool(dry_run_raw.get("enabled", False)),
        primary_candidate_configuration=str(
            dry_run_raw.get(
                "primary_candidate_configuration",
                ManualDryRunDesignConfig().primary_candidate_configuration,
            )
        ),
        secondary_candidate_configurations=tuple(
            str(value)
            for value in (
                secondary_raw
                if secondary_raw
                else ManualDryRunDesignConfig().secondary_candidate_configurations
            )
        ),
        horizon_days=int(dry_run_raw.get("horizon_days", 60)),
        top_n=int(dry_run_raw.get("top_n", 5)),
        cost_bps=int(dry_run_raw.get("cost_bps", 50)),
        output_plan_file=str(dry_run_raw.get("output_plan_file", "manual_dry_run_plan.json")),
        output_candidate_snapshot_file=str(
            dry_run_raw.get("output_candidate_snapshot_file", "manual_dry_run_candidate_snapshot.csv")
        ),
        output_gate_status_file=str(
            dry_run_raw.get("output_gate_status_file", "manual_dry_run_gate_status.csv")
        ),
        output_observation_template_file=str(
            dry_run_raw.get(
                "output_observation_template_file",
                "manual_dry_run_observation_template.csv",
            )
        ),
        output_readiness_report_file=str(
            dry_run_raw.get("output_readiness_report_file", "manual_dry_run_readiness_report.json")
        ),
    )
    expansion_raw = raw.get("data_expansion_review") or {}
    primary_observation_raw = expansion_raw.get("primary_observation_tickers")
    data_expansion_review = DataExpansionReviewConfig(
        enabled=bool(expansion_raw.get("enabled", False)),
        ticker_categories_file=str(
            expansion_raw.get("ticker_categories_file", "data/ticker_categories.csv")
        ),
        universe_file=str(expansion_raw.get("universe_file", "data/tickers_sp500.txt")),
        historical_membership_file=str(
            expansion_raw.get("historical_membership_file", "data/historical_membership.csv")
        ),
        max_unknown_in_primary_snapshot=int(expansion_raw.get("max_unknown_in_primary_snapshot", 5)),
        primary_observation_tickers=tuple(
            str(value).upper()
            for value in (
                primary_observation_raw
                if primary_observation_raw
                else DataExpansionReviewConfig().primary_observation_tickers
            )
        ),
        output_sector_mapping_report_file=str(
            expansion_raw.get(
                "output_sector_mapping_report_file",
                "sector_mapping_expansion_report.json",
            )
        ),
        output_sector_quality_report_file=str(
            expansion_raw.get(
                "output_sector_quality_report_file",
                "sector_mapping_quality_report.json",
            )
        ),
        output_pit_requirements_report_file=str(
            expansion_raw.get(
                "output_pit_requirements_report_file",
                "pit_data_requirements_report.json",
            )
        ),
        output_historical_membership_quality_report_file=str(
            expansion_raw.get(
                "output_historical_membership_quality_report_file",
                "historical_membership_quality_report.json",
            )
        ),
        output_pit_membership_gap_report_file=str(
            expansion_raw.get(
                "output_pit_membership_gap_report_file",
                "pit_membership_gap_report.csv",
            )
        ),
        output_data_readiness_gate_report_file=str(
            expansion_raw.get(
                "output_data_readiness_gate_report_file",
                "data_readiness_gate_report.json",
            )
        ),
        output_pit_coverage_by_replay_date_file=str(
            expansion_raw.get(
                "output_pit_coverage_by_replay_date_file",
                "pit_coverage_by_replay_date.csv",
            )
        ),
        output_pit_ticker_membership_coverage_file=str(
            expansion_raw.get(
                "output_pit_ticker_membership_coverage_file",
                "pit_ticker_membership_coverage.csv",
            )
        ),
        output_pit_membership_validation_issues_file=str(
            expansion_raw.get(
                "output_pit_membership_validation_issues_file",
                "pit_membership_validation_issues.csv",
            )
        ),
        output_pit_readiness_report_file=str(
            expansion_raw.get(
                "output_pit_readiness_report_file",
                "pit_readiness_report.json",
            )
        ),
    )
    curation_raw = raw.get("historical_membership_curation") or {}
    historical_membership_curation = HistoricalMembershipCurationConfig(
        enabled=bool(curation_raw.get("enabled", False)),
        template_file=str(curation_raw.get("template_file", "data/historical_membership.template.csv")),
        staging_file=str(curation_raw.get("staging_file", "data/historical_membership.staging.csv")),
        production_file=str(curation_raw.get("production_file", "data/historical_membership.csv")),
        source_registry_template_file=str(
            curation_raw.get(
                "source_registry_template_file",
                "data/historical_membership_sources.template.csv",
            )
        ),
        verification_log_template_file=str(
            curation_raw.get(
                "verification_log_template_file",
                "data/historical_membership_verification_log.template.csv",
            )
        ),
        source_registry_file=str(
            curation_raw.get("source_registry_file", "data/historical_membership_sources.csv")
        ),
        verification_log_file=str(
            curation_raw.get("verification_log_file", "data/historical_membership_verification_log.csv")
        ),
        output_curation_report_file=str(
            curation_raw.get(
                "output_curation_report_file",
                "historical_membership_curation_report.json",
            )
        ),
        output_staging_issues_file=str(
            curation_raw.get(
                "output_staging_issues_file",
                "historical_membership_staging_issues.csv",
            )
        ),
        output_source_audit_file=str(
            curation_raw.get(
                "output_source_audit_file",
                "historical_membership_source_audit.csv",
            )
        ),
    )
    work_queue_raw = raw.get("historical_membership_work_queue") or {}
    historical_membership_work_queue = HistoricalMembershipWorkQueueConfig(
        enabled=bool(work_queue_raw.get("enabled", False)),
        universe_file=str(work_queue_raw.get("universe_file", "data/tickers_sp500.txt")),
        ticker_categories_file=str(
            work_queue_raw.get("ticker_categories_file", "data/ticker_categories.csv")
        ),
        staging_file=str(work_queue_raw.get("staging_file", "data/historical_membership.staging.csv")),
        production_file=str(work_queue_raw.get("production_file", "data/historical_membership.csv")),
        source_registry_file=str(
            work_queue_raw.get("source_registry_file", "data/historical_membership_sources.csv")
        ),
        verification_log_file=str(
            work_queue_raw.get("verification_log_file", "data/historical_membership_verification_log.csv")
        ),
        replay_scores_file=str(
            work_queue_raw.get("replay_scores_file", "historical_replay_scores.csv")
        ),
        manual_dry_run_snapshot_file=str(
            work_queue_raw.get(
                "manual_dry_run_snapshot_file",
                "manual_dry_run_candidate_snapshot.csv",
            )
        ),
        output_collection_queue_file=str(
            work_queue_raw.get(
                "output_collection_queue_file",
                "historical_membership_collection_queue.csv",
            )
        ),
        output_source_review_queue_file=str(
            work_queue_raw.get(
                "output_source_review_queue_file",
                "historical_membership_source_review_queue.csv",
            )
        ),
        output_staging_summary_file=str(
            work_queue_raw.get(
                "output_staging_summary_file",
                "historical_membership_staging_validation_summary.csv",
            )
        ),
        output_report_file=str(
            work_queue_raw.get(
                "output_report_file",
                "historical_membership_work_queue_report.json",
            )
        ),
    )
    batch_raw = raw.get("historical_membership_batch") or {}
    target_tickers_raw = batch_raw.get("target_tickers")
    historical_membership_batch = HistoricalMembershipBatchConfig(
        enabled=bool(batch_raw.get("enabled", False)),
        batch_id=str(batch_raw.get("batch_id", "batch1_primary_observation")),
        target_tickers=tuple(
            str(value).upper()
            for value in (
                target_tickers_raw
                if target_tickers_raw
                else HistoricalMembershipBatchConfig().target_tickers
            )
        ),
        collection_queue_file=str(
            batch_raw.get(
                "collection_queue_file",
                "historical_membership_collection_queue.csv",
            )
        ),
        output_required_records_file=str(
            batch_raw.get(
                "output_required_records_file",
                "historical_membership_batch1_required_records.csv",
            )
        ),
        output_verification_checklist_file=str(
            batch_raw.get(
                "output_verification_checklist_file",
                "historical_membership_batch1_verification_checklist.csv",
            )
        ),
        output_plan_file=str(
            batch_raw.get("output_plan_file", "historical_membership_batch1_plan.json")
        ),
        staging_template_file=str(
            batch_raw.get(
                "staging_template_file",
                "data/historical_membership.staging.batch1.template.csv",
            )
        ),
        source_registry_template_file=str(
            batch_raw.get(
                "source_registry_template_file",
                "data/historical_membership_sources.batch1.template.csv",
            )
        ),
        verification_log_template_file=str(
            batch_raw.get(
                "verification_log_template_file",
                "data/historical_membership_verification_log.batch1.template.csv",
            )
        ),
        collection_doc_file=str(
            batch_raw.get(
                "collection_doc_file",
                "docs/HISTORICAL_MEMBERSHIP_BATCH1_COLLECTION.md",
            )
        ),
    )
    kap_event_research = _parse_kap_event_research_config(raw.get("kap_event_research") or {})
    return ScoringConfig(
        universe=str(raw.get("universe", "sp500")),
        benchmark=str(raw.get("benchmark", "SPY")).upper(),
        ticker_file=Path(ticker_file_value) if ticker_file_value else None,
        data_dir=Path(raw.get("data_dir", f"data/market_data/{raw.get('universe', 'sp500')}")),
        benchmark_dir=Path(raw.get("benchmark_dir", "data/market_data/benchmarks")),
        output_dir=Path(raw.get("output_dir", "outputs/scoring")),
        ticker_categories_file=Path(raw.get("ticker_categories_file", "data/ticker_categories.csv")),
        model_version=str(raw.get("model_version", "stock_scoring_mvp_v1")),
        min_history_days=int(raw.get("min_history_days", 120)),
        trend_window=int(raw.get("trend_window", 100)),
        stale_after_days=int(raw.get("stale_after_days", 3)),
        min_price=float(raw.get("min_price", 5.0)),
        min_avg_volume=float(raw.get("min_avg_volume", 200_000.0)),
        universe_display_name=raw.get("universe_display_name"),
        universe_note=raw.get("universe_note") or DEFAULT_UNIVERSE_NOTES.get(str(raw.get("universe", "sp500")).lower()),
        candidate_threshold=float(raw.get("candidate_threshold", 70.0)),
        candidate_score_floor=float(raw.get("candidate_score_floor", 65.0)),
        candidate_top_percentile=float(raw.get("candidate_top_percentile", 0.15)),
        candidate_min_count=int(raw.get("candidate_min_count", 5)),
        avoid_threshold=float(raw.get("avoid_threshold", 35.0)),
        high_volatility_score_cutoff=float(raw.get("high_volatility_score_cutoff", 35.0)),
        factor_weights=default_weights,
        forward_shadow=forward_shadow,
        fundamental_data=fundamental_data,
        universe_tracking=universe_tracking,
        score_return_validation=score_return_validation,
        historical_score_replay=historical_score_replay,
        score_diagnostics=score_diagnostics,
        ranking_strategy_validation=ranking_strategy_validation,
        ranking_robustness=ranking_robustness,
        ranking_portfolio_simulation=ranking_portfolio_simulation,
        risk_controlled_portfolio_validation=risk_controlled_portfolio_validation,
        decision_gate_review=decision_gate_review,
        paper_readiness_review=paper_readiness_review,
        extended_oos_validation=extended_oos_validation,
        manual_dry_run_design=manual_dry_run_design,
        data_expansion_review=data_expansion_review,
        historical_membership_curation=historical_membership_curation,
        historical_membership_work_queue=historical_membership_work_queue,
        historical_membership_batch=historical_membership_batch,
        kap_event_research=kap_event_research,
    )


def _parse_kap_event_research_config(raw: dict[str, Any]) -> KapEventResearchConfig:
    output_dir_raw = raw.get("output_dir")
    return KapEventResearchConfig(
        enabled=bool(raw.get("enabled", False)),
        output_dir=Path(output_dir_raw) if output_dir_raw else Path("outputs/scoring"),
        manual_events_file=str(raw.get("manual_events_file", "data/kap_events.manual.csv")),
        label_cache_file=str(raw.get("label_cache_file", "kap_event_label_cache.csv")),
        raw_cache_dir=str(raw.get("raw_cache_dir", "data/kap_raw_cache")),
        market_data_dir=str(raw.get("market_data_dir", "data/market_data/bist")),
        benchmark_file=str(raw.get("benchmark_file", "data/market_data/bist/XU100.csv")),
        benchmark=str(raw.get("benchmark", "XU100")).upper(),
        horizons=tuple(int(value) for value in raw.get("horizons", [1, 5, 20, 60])),
        min_events_for_watch=int(raw.get("min_events_for_watch", 20)),
        min_events_for_evidence=int(raw.get("min_events_for_evidence", 50)),
        require_explicit_provenance=bool(raw.get("require_explicit_provenance", True)),
        output_events_file=str(raw.get("output_events_file", "kap_events_normalized.csv")),
        output_labels_file=str(raw.get("output_labels_file", "kap_event_labels.csv")),
        output_study_file=str(raw.get("output_study_file", "kap_event_study.csv")),
        output_type_summary_file=str(
            raw.get("output_type_summary_file", "kap_event_type_summary.csv")
        ),
        output_decision_gate_file=str(
            raw.get("output_decision_gate_file", "kap_event_decision_gate.json")
        ),
        output_readiness_report_file=str(
            raw.get("output_readiness_report_file", "kap_real_data_readiness_report.json")
        ),
    )


def load_kap_event_research_config(path: str | Path) -> KapEventResearchConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if "kap_event_research" in raw:
        return _parse_kap_event_research_config(raw["kap_event_research"])
    return _parse_kap_event_research_config(raw)
