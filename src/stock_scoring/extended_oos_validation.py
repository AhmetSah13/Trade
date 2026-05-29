from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ExtendedOosValidationConfig, ScoringConfig
from .historical_score_replay import get_trading_dates, select_replay_dates
from .paper_readiness_review import resolve_candidate_specs
from .ranking_robustness import build_benchmark_regime_lookup, load_sector_map
from .risk_controlled_portfolio_validation import (
    VALIDATION_COMPLETED,
    build_controlled_equity,
    build_controlled_summary,
)
from .score_return_validation import INTERPRETATION_GUARDRAILS, _sanitize_report

SUMMARY_COLUMNS = [
    "generated_at",
    "candidate_name",
    "ranking_model",
    "risk_control_rule",
    "horizon_days",
    "top_n",
    "cost_bps",
    "oos_definition",
    "replay_frequency",
    "oos_start_date",
    "oos_end_date",
    "completed_oos_rebalances",
    "total_return",
    "excess_total_return",
    "max_drawdown",
    "return_to_drawdown_ratio",
    "positive_period_rate",
    "average_turnover",
    "average_exposure",
    "sample_note",
    "readiness_impact",
]

FREQUENCY_COLUMNS = [
    "generated_at",
    "candidate_name",
    "replay_frequency",
    "oos_definition",
    "completed_oos_rebalances",
    "average_period_return",
    "excess_total_return",
    "max_drawdown",
    "turnover_estimate",
    "signal_stability_note",
]

CANDIDATE_RESULT_COLUMNS = [
    "generated_at",
    "candidate_name",
    "test_name",
    "metric_name",
    "metric_value",
    "threshold_value",
    "pass_fail",
    "diagnostic_note",
]

DEFAULT_CANDIDATE_CONFIGS = (
    "no_risk_no_pullback__skip_negative_benchmark_60d__60d_top5_50bps",
    "momentum_trend_liquidity_equal__keep_existing_if_still_top_10__60d_top5_50bps",
    "liquidity_heavy__keep_existing_if_still_top_20__60d_top5_50bps",
    "production_final_score__no_filter__60d_top5_50bps",
)

DO_NOT_DO_NEXT = [
    "Do not start paper trading or live execution from extended OOS outputs alone.",
    "Do not treat weekly or biweekly sample inflation as equivalent to monthly evidence.",
    "Do not replace production final_score without governance review.",
    "Do not use expanded OOS windows to ignore drawdown or PIT limitations.",
    "Do not treat manual dry-run design readiness as broker or order authorization.",
]

LIMITATIONS = [
    "Extended OOS analysis reuses monthly historical replay baskets; higher-frequency schedules are sensitivity-only.",
    "Biweekly and weekly counts may reflect overlap inflation without independent rescoring at each date.",
    "Friction sensitivity uses fixed bps assumptions, not live execution simulation.",
    "PIT/survivorship limitations remain unless historical membership data is added.",
]


def resolve_oos_window(
    oos_definition: str,
    *,
    data_end: pd.Timestamp,
    replay_start: pd.Timestamp,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp(data_end).normalize()
    if oos_definition == "oos_2025_plus":
        start = pd.Timestamp("2025-01-01").normalize()
    elif oos_definition == "oos_2024_plus":
        start = pd.Timestamp("2024-01-01").normalize()
    elif oos_definition == "oos_last_24_months":
        start = (end - pd.DateOffset(months=24)).normalize()
    elif oos_definition == "rolling_year_holdout":
        start = (end - pd.DateOffset(years=1)).normalize()
    else:
        start = pd.Timestamp("2025-01-01").normalize()
    start = max(start, pd.Timestamp(replay_start).normalize())
    return start, end


def normalize_frequency_key(frequency: str) -> str:
    key = frequency.strip().lower()
    if key in {"m", "me", "ms", "monthly"}:
        return "monthly"
    if key in {"w", "weekly"}:
        return "weekly"
    if key in {"2w", "biweekly", "bi-weekly"}:
        return "biweekly"
    return key


def select_replay_dates_extended(
    trading_dates: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    frequency: str,
) -> list[str]:
    normalized = normalize_frequency_key(frequency)
    if normalized == "biweekly":
        mask = (trading_dates >= start) & (trading_dates <= end)
        dates = trading_dates[mask]
        if dates.empty:
            return []
        series = pd.Series(dates, index=dates)
        candidates = pd.DatetimeIndex(series.groupby(dates.to_period("2W")).max().values)
        from .historical_score_replay import resolve_trading_date

        return sorted(
            dict.fromkeys(resolve_trading_date(candidate, trading_dates) for candidate in candidates)
        )
    freq_token = "M" if normalized == "monthly" else "W"
    return select_replay_dates(trading_dates, start, end, freq_token)


def count_scheduled_rebalances(
    schedule_dates: list[str],
    *,
    oos_start: pd.Timestamp,
    oos_end: pd.Timestamp,
    horizon_days: int,
    trading_dates: pd.DatetimeIndex,
) -> int:
    count = 0
    for run_date in schedule_dates:
        run_ts = pd.Timestamp(run_date).normalize()
        if run_ts < oos_start or run_ts > oos_end:
            continue
        completion = run_ts + pd.Timedelta(days=int(horizon_days * 7 / 5))
        if completion <= oos_end + pd.Timedelta(days=horizon_days):
            if trading_dates.empty or run_ts <= trading_dates.max():
                count += 1
    return count


def filter_topn_for_candidate(
    topn_df: pd.DataFrame,
    *,
    ranking_model: str,
    horizon_days: int,
    top_n: int,
    cost_bps: int,
    schedule_dates: set[str],
    oos_start: pd.Timestamp,
    oos_end: pd.Timestamp,
) -> pd.DataFrame:
    if topn_df.empty:
        return topn_df
    frame = topn_df.copy()
    frame["_run_ts"] = pd.to_datetime(frame["run_date"], errors="coerce")
    mask = (
        (frame["ranking_model"] == ranking_model)
        & (frame["horizon_days"] == horizon_days)
        & (frame["top_n"] == top_n)
        & (frame["cost_bps"] == cost_bps)
        & (frame["_run_ts"] >= oos_start)
        & (frame["_run_ts"] <= oos_end)
        & (frame["run_date"].astype(str).isin(schedule_dates))
    )
    return frame[mask].drop(columns=["_run_ts"], errors="ignore").reset_index(drop=True)


def simulate_candidate_metrics(
    *,
    topn_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    regime_lookup: pd.DataFrame,
    sector_map: dict[str, str],
    spec: dict[str, object],
    schedule_dates: list[str],
    oos_start: pd.Timestamp,
    oos_end: pd.Timestamp,
    generated_at: str,
) -> dict[str, object]:
    model = str(spec["ranking_model"])
    rule = str(spec["risk_control_rule"])
    horizon = int(spec["horizon_days"])
    top_n = int(spec["top_n"])
    cost_bps = int(spec["cost_bps"])
    schedule_set = set(schedule_dates)
    filtered_topn = filter_topn_for_candidate(
        topn_df,
        ranking_model=model,
        horizon_days=horizon,
        top_n=top_n,
        cost_bps=cost_bps,
        schedule_dates=schedule_set,
        oos_start=oos_start,
        oos_end=oos_end,
    )
    completed = int((filtered_topn["validation_status"].astype(str) == VALIDATION_COMPLETED).sum())
    if filtered_topn.empty:
        return {
            "completed_oos_rebalances": 0,
            "total_return": pd.NA,
            "excess_total_return": pd.NA,
            "max_drawdown": pd.NA,
            "return_to_drawdown_ratio": pd.NA,
            "positive_period_rate": pd.NA,
            "average_turnover": pd.NA,
            "average_exposure": pd.NA,
            "sample_note": "NO_SAMPLE",
        }

    equity, _ = build_controlled_equity(
        filtered_topn,
        detail_df,
        regime_lookup,
        sector_map,
        generated_at,
        (rule,),
    )
    summary = build_controlled_summary(equity, filtered_topn, generated_at)
    if summary.empty:
        return {
            "completed_oos_rebalances": completed,
            "total_return": pd.NA,
            "excess_total_return": pd.NA,
            "max_drawdown": pd.NA,
            "return_to_drawdown_ratio": pd.NA,
            "positive_period_rate": pd.NA,
            "average_turnover": pd.NA,
            "average_exposure": pd.NA,
            "sample_note": "NO_SAMPLE",
        }
    row = summary.iloc[0]
    return {
        "completed_oos_rebalances": completed,
        "total_return": row.get("total_return"),
        "excess_total_return": row.get("excess_total_return"),
        "max_drawdown": row.get("max_drawdown"),
        "return_to_drawdown_ratio": row.get("return_to_drawdown_ratio"),
        "positive_period_rate": row.get("positive_period_rate"),
        "average_turnover": row.get("average_turnover"),
        "average_exposure": row.get("average_exposure"),
        "sample_note": row.get("sample_note", "OK_SAMPLE"),
    }


def build_extended_oos_summary(
    inputs: dict[str, object],
    config: ExtendedOosValidationConfig,
    generated_at: str,
) -> pd.DataFrame:
    topn_df = _as_dataframe(inputs.get("ranking_strategy_topn"))
    detail_df = _as_dataframe(inputs.get("ranking_strategy_validation_detail"))
    benchmark_df = _as_dataframe(inputs.get("benchmark_prices"))
    sector_map = inputs.get("sector_map")
    if not isinstance(sector_map, dict):
        sector_map = {}
    regime_lookup = build_benchmark_regime_lookup(benchmark_df)
    trading_dates = get_trading_dates(benchmark_df)
    if trading_dates.empty and not topn_df.empty:
        trading_dates = pd.DatetimeIndex(
            pd.to_datetime(topn_df["run_date"], errors="coerce").dropna().sort_values().unique()
        )
    replay_start = pd.Timestamp(trading_dates.min()) if len(trading_dates) else pd.Timestamp("2022-01-01")
    data_end = pd.Timestamp(trading_dates.max()) if len(trading_dates) else pd.Timestamp.utcnow()

    specs = resolve_candidate_specs(config.candidate_configurations or DEFAULT_CANDIDATE_CONFIGS)
    rows: list[dict[str, object]] = []
    for spec in specs:
        candidate_name = str(spec["candidate_name"])
        for oos_definition in config.oos_definitions:
            oos_start, oos_end = resolve_oos_window(
                oos_definition, data_end=data_end, replay_start=replay_start
            )
            for frequency in config.replay_frequencies:
                schedule = select_replay_dates_extended(
                    trading_dates,
                    oos_start,
                    oos_end,
                    normalize_frequency_key(frequency),
                )
                schedule = [
                    date
                    for date in schedule
                    if oos_start <= pd.Timestamp(date).normalize() <= oos_end
                ]
                metrics = simulate_candidate_metrics(
                    topn_df=topn_df,
                    detail_df=detail_df,
                    regime_lookup=regime_lookup,
                    sector_map=sector_map,
                    spec=spec,
                    schedule_dates=schedule,
                    oos_start=oos_start,
                    oos_end=oos_end,
                    generated_at=generated_at,
                )
                rows.append(
                    {
                        "generated_at": generated_at,
                        "candidate_name": candidate_name,
                        "ranking_model": spec["ranking_model"],
                        "risk_control_rule": spec["risk_control_rule"],
                        "horizon_days": spec["horizon_days"],
                        "top_n": spec["top_n"],
                        "cost_bps": spec["cost_bps"],
                        "oos_definition": oos_definition,
                        "replay_frequency": normalize_frequency_key(frequency),
                        "oos_start_date": oos_start.date().isoformat(),
                        "oos_end_date": oos_end.date().isoformat(),
                        **metrics,
                        "readiness_impact": _readiness_impact(
                            completed=int(metrics["completed_oos_rebalances"]),
                            min_required=config.min_oos_rebalances_for_paper,
                            frequency=normalize_frequency_key(frequency),
                            oos_definition=oos_definition,
                        ),
                    }
                )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS) if rows else _empty_summary_frame()


def build_frequency_comparison(
    summary_df: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if summary_df.empty:
        return _empty_frequency_frame()
    rows: list[dict[str, object]] = []
    monthly_ref: dict[tuple[str, str], float | None] = {}
    for _, row in summary_df[summary_df["replay_frequency"] == "monthly"].iterrows():
        key = (str(row["candidate_name"]), str(row["oos_definition"]))
        monthly_ref[key] = _float_or_none(row.get("excess_total_return"))

    for (candidate_name, oos_definition), group in summary_df.groupby(
        ["candidate_name", "oos_definition"], sort=True
    ):
        monthly_excess = monthly_ref.get((candidate_name, oos_definition))
        for _, row in group.iterrows():
            excess = _float_or_none(row.get("excess_total_return"))
            freq = str(row["replay_frequency"])
            note = _signal_stability_note(
                frequency=freq,
                completed=int(row.get("completed_oos_rebalances") or 0),
                excess=excess,
                monthly_excess=monthly_excess,
            )
            period_returns = _float_or_none(row.get("total_return"))
            avg_period = (
                period_returns / max(int(row.get("completed_oos_rebalances") or 1), 1)
                if period_returns is not None
                else None
            )
            rows.append(
                {
                    "generated_at": generated_at,
                    "candidate_name": candidate_name,
                    "replay_frequency": freq,
                    "oos_definition": oos_definition,
                    "completed_oos_rebalances": row.get("completed_oos_rebalances"),
                    "average_period_return": avg_period,
                    "excess_total_return": excess,
                    "max_drawdown": row.get("max_drawdown"),
                    "turnover_estimate": row.get("average_turnover"),
                    "signal_stability_note": note,
                }
            )
    return pd.DataFrame(rows, columns=FREQUENCY_COLUMNS)


def build_candidate_test_results(
    *,
    summary_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    sector_map: dict[str, str],
    config: ExtendedOosValidationConfig,
    generated_at: str,
) -> pd.DataFrame:
    if summary_df.empty:
        return _empty_candidate_results_frame()

    specs = resolve_candidate_specs(config.candidate_configurations or DEFAULT_CANDIDATE_CONFIGS)
    rows: list[dict[str, object]] = []
    primary = summary_df[
        (summary_df["oos_definition"] == "oos_2025_plus")
        & (summary_df["replay_frequency"] == "monthly")
        & (summary_df["cost_bps"] == 50)
    ]
    monthly_2024 = summary_df[
        (summary_df["oos_definition"] == "oos_2024_plus")
        & (summary_df["replay_frequency"] == "monthly")
        & (summary_df["cost_bps"] == 50)
    ]
    production_row = primary[primary["candidate_name"].str.contains("production_final_score", na=False)]
    production_excess = (
        _float_or_none(production_row.iloc[0].get("excess_total_return")) if not production_row.empty else None
    )

    for spec in specs:
        candidate_name = str(spec["candidate_name"])
        base = primary[primary["candidate_name"] == candidate_name]
        alt = monthly_2024[monthly_2024["candidate_name"] == candidate_name]
        row = base.iloc[0] if not base.empty else (alt.iloc[0] if not alt.empty else None)
        if row is None:
            continue

        completed = int(row.get("completed_oos_rebalances") or 0)
        completed_2024 = int(alt.iloc[0].get("completed_oos_rebalances") or 0) if not alt.empty else completed
        max_dd = _float_or_none(row.get("max_drawdown"))
        excess = _float_or_none(row.get("excess_total_return"))
        pos_rate = _float_or_none(row.get("positive_period_rate"))
        turnover = _float_or_none(row.get("average_turnover"))

        rows.append(
            _result_row(
                generated_at,
                candidate_name,
                "oos_sample_24",
                "completed_oos_rebalances",
                completed_2024,
                config.min_oos_rebalances_for_paper,
                "pass" if completed_2024 >= config.min_oos_rebalances_for_paper else "fail",
                "Uses oos_2024_plus monthly observable completed baskets as primary expansion check.",
            )
        )
        rows.append(
            _result_row(
                generated_at,
                candidate_name,
                "drawdown_25",
                "max_drawdown",
                max_dd,
                config.max_acceptable_drawdown,
                "pass" if max_dd is not None and max_dd > config.max_acceptable_drawdown else "fail",
                "Drawdown relative to -25% paper governance threshold (oos_2025_plus monthly).",
            )
        )
        rows.append(
            _result_row(
                generated_at,
                candidate_name,
                "drawdown_35",
                "max_drawdown",
                max_dd,
                config.caution_drawdown,
                "pass" if max_dd is not None and max_dd > config.caution_drawdown else "warning",
                "Drawdown relative to -35% caution threshold (oos_2025_plus monthly).",
            )
        )
        rows.append(
            _result_row(
                generated_at,
                candidate_name,
                "positive_period_rate",
                "positive_period_rate",
                pos_rate,
                0.45,
                "pass" if pos_rate is not None and pos_rate >= 0.45 else "caution",
                "Positive period rate on oos_2025_plus monthly window.",
            )
        )
        rows.append(
            _result_row(
                generated_at,
                candidate_name,
                "excess_return_positive",
                "excess_total_return",
                excess,
                0.0,
                "pass" if excess is not None and excess > 0 else "fail",
                "Excess total return on oos_2025_plus monthly window.",
            )
        )
        rows.append(
            _result_row(
                generated_at,
                candidate_name,
                "turnover_excess",
                "average_turnover",
                turnover,
                0.85,
                "pass" if turnover is None or turnover < 0.85 else "warning",
                "Turnover stress threshold for fixed bps friction model.",
            )
        )
        if production_excess is not None and excess is not None:
            rows.append(
                _result_row(
                    generated_at,
                    candidate_name,
                    "beats_production_baseline",
                    "excess_vs_production",
                    excess - production_excess,
                    0.0,
                    "pass" if excess > production_excess else "fail",
                    "Candidate excess total return vs production baseline on oos_2025_plus monthly.",
                )
            )
        unknown_share = _unknown_sector_share(
            topn_df, detail_df, str(spec["ranking_model"]), int(spec["horizon_days"]), int(spec["top_n"]), sector_map
        )
        rows.append(
            _result_row(
                generated_at,
                candidate_name,
                "sector_unknown_share",
                "unknown_sector_share",
                unknown_share,
                0.20,
                "pass" if unknown_share is not None and unknown_share < 0.20 else "caution",
                "Unknown sector share in candidate selections.",
            )
        )
        rows.extend(
            _friction_sensitivity_rows(
                topn_df=topn_df,
                spec=spec,
                config=config,
                generated_at=generated_at,
                candidate_name=candidate_name,
            )
        )
        rows.append(
            _frequency_consistency_row(
                generated_at=generated_at,
                candidate_name=candidate_name,
                summary_df=summary_df,
                oos_definition="oos_2025_plus",
            )
        )

    return pd.DataFrame(rows, columns=CANDIDATE_RESULT_COLUMNS)


def build_data_quality_report(
    *,
    config: ScoringConfig,
    validation_config: ExtendedOosValidationConfig,
    inputs: dict[str, object],
    generated_at: str,
) -> dict[str, object]:
    universe_tickers = _load_universe_tickers(config)
    sector_map = inputs.get("sector_map")
    if not isinstance(sector_map, dict):
        sector_map = load_sector_map(config.ticker_categories_file)

    market_stats = _scan_market_data(config.data_dir, universe_tickers, config.stale_after_days)
    benchmark_df = _as_dataframe(inputs.get("benchmark_prices"))
    trading_dates = get_trading_dates(benchmark_df)
    if not trading_dates.empty:
        market_stats["trading_dates"] = trading_dates
        market_stats["data_end"] = pd.Timestamp(trading_dates.max())
        market_stats["replay_start"] = pd.Timestamp(trading_dates.min())
    benchmark_stats = _scan_benchmark_data(config.benchmark_dir, config.benchmark)

    mapped = sum(1 for ticker in universe_tickers if sector_map.get(ticker.upper()))
    unknown = [ticker for ticker in universe_tickers if sector_map.get(ticker.upper(), "unknown") == "unknown"]
    coverage_rate = mapped / len(universe_tickers) if universe_tickers else 0.0
    unknown_share = len(unknown) / len(universe_tickers) if universe_tickers else 0.0

    pit_report = inputs.get("point_in_time_report")
    if not isinstance(pit_report, dict):
        pit_report = {}

    oos_windows = {
        definition: {
            "monthly_scheduled_dates": len(
                select_replay_dates_extended(
                    market_stats["trading_dates"],
                    market_stats["replay_start"],
                    resolve_oos_window(
                        definition,
                        data_end=market_stats["data_end"],
                        replay_start=market_stats["replay_start"],
                    )[0],
                    "monthly",
                )
            )
        }
        for definition in validation_config.oos_definitions
    }

    blockers: list[str] = []
    if unknown_share >= 0.15:
        blockers.append("SECTOR_MAPPING_GAPS")
    if market_stats["missing_tickers"]:
        blockers.append("MISSING_MARKET_DATA")
    if pit_report.get("point_in_time_mode") == "local_snapshot":
        blockers.append("PIT_LOCAL_SNAPSHOT")
    if market_stats["stale_tickers"]:
        blockers.append("STALE_MARKET_DATA")

    return {
        "generated_at": generated_at,
        "ticker_count": len(universe_tickers),
        "market_data_start_date": market_stats["market_start"],
        "market_data_end_date": market_stats["market_end"],
        "benchmark_start_date": benchmark_stats.get("start_date"),
        "benchmark_end_date": benchmark_stats.get("end_date"),
        "ticker_categories_coverage_rate": round(coverage_rate, 4),
        "unknown_sector_count": len(unknown),
        "unknown_sector_share": round(unknown_share, 4),
        "missing_market_data_tickers": market_stats["missing_tickers"][:25],
        "stale_market_data_tickers": market_stats["stale_tickers"][:25],
        "oos_window_availability": oos_windows,
        "replay_frequency_feasibility": {
            "monthly": "supported_with_existing_replay",
            "biweekly": "schedule_only_without_rescoring",
            "weekly": "schedule_only_without_rescoring",
        },
        "pit_survivorship_status": str(
            pit_report.get("point_in_time_mode", config.universe_tracking.point_in_time_mode)
        ),
        "data_quality_blockers": blockers,
        "recommended_data_expansion_actions": _recommended_data_actions(blockers, unknown_share),
    }


def build_extended_oos_readiness_report(
    *,
    generated_at: str,
    summary_df: pd.DataFrame,
    frequency_df: pd.DataFrame,
    candidate_results_df: pd.DataFrame,
    data_quality: dict[str, object],
    paper_gate_df: pd.DataFrame,
    config: ExtendedOosValidationConfig,
) -> dict[str, object]:
    evaluated = summary_df.to_dict(orient="records") if not summary_df.empty else []
    gate_update = _paper_readiness_gate_update(
        summary_df, candidate_results_df, data_quality, config, paper_gate_df
    )
    strongest = _strongest_candidate(summary_df, candidate_results_df)
    rejected = _rejected_candidates(candidate_results_df)
    verdict = _overall_verdict(summary_df, candidate_results_df, data_quality, strongest)

    return {
        "generated_at": generated_at,
        "status": "SUCCESS" if not summary_df.empty else "INSUFFICIENT_INPUT",
        "overall_verdict": verdict,
        "evaluated_candidates": evaluated,
        "oos_expansion_findings": _oos_expansion_findings(summary_df),
        "frequency_sensitivity_findings": _frequency_findings(frequency_df),
        "data_quality_findings": _data_quality_findings(data_quality),
        "sector_mapping_findings": _sector_findings(data_quality),
        "pit_survivorship_findings": _pit_findings(data_quality),
        "friction_sensitivity_findings": _friction_findings(candidate_results_df),
        "paper_readiness_gate_update": gate_update,
        "strongest_candidate_after_extension": strongest,
        "candidates_rejected_after_extension": rejected,
        "minimum_requirements_still_missing": _minimum_still_missing(gate_update, data_quality),
        "recommended_next_big_step": _recommended_next_step(verdict),
        "do_not_do_next": list(DO_NOT_DO_NEXT),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS)
        + [
            "Extended OOS evidence improves sample context but does not authorize paper or live trading.",
            "Manual dry-run design candidate is not paper-ready approval.",
        ],
        "limitations": list(LIMITATIONS),
    }


def run_extended_oos_validation(
    *,
    config: ScoringConfig,
    validation_config: ExtendedOosValidationConfig,
    inputs: dict[str, object],
    generated_at: str | None,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    if _inputs_are_empty(inputs):
        report = build_extended_oos_readiness_report(
            generated_at=generated,
            summary_df=_empty_summary_frame(),
            frequency_df=_empty_frequency_frame(),
            candidate_results_df=_empty_candidate_results_frame(),
            data_quality={},
            paper_gate_df=_as_dataframe(inputs.get("paper_readiness_gate")),
            config=validation_config,
        )
        report["status"] = "INSUFFICIENT_INPUT"
        return {
            "extended_oos_summary": _empty_summary_frame(),
            "extended_oos_frequency_comparison": _empty_frequency_frame(),
            "extended_oos_candidate_results": _empty_candidate_results_frame(),
            "data_expansion_quality_report": {"generated_at": generated, "status": "INSUFFICIENT_INPUT"},
            "extended_oos_readiness_report": report,
        }

    sector_map = load_sector_map(config.ticker_categories_file)
    inputs = {**inputs, "sector_map": sector_map}
    summary_df = build_extended_oos_summary(inputs, validation_config, generated)
    frequency_df = build_frequency_comparison(summary_df, generated)
    candidate_results_df = build_candidate_test_results(
        summary_df=summary_df,
        topn_df=_as_dataframe(inputs.get("ranking_strategy_topn")),
        detail_df=_as_dataframe(inputs.get("ranking_strategy_validation_detail")),
        sector_map=sector_map,
        config=validation_config,
        generated_at=generated,
    )
    data_quality = build_data_quality_report(
        config=config,
        validation_config=validation_config,
        inputs=inputs,
        generated_at=generated,
    )
    paper_gate_df = _as_dataframe(inputs.get("paper_readiness_gate"))
    report = build_extended_oos_readiness_report(
        generated_at=generated,
        summary_df=summary_df,
        frequency_df=frequency_df,
        candidate_results_df=candidate_results_df,
        data_quality=data_quality,
        paper_gate_df=paper_gate_df,
        config=validation_config,
    )
    return {
        "extended_oos_summary": summary_df,
        "extended_oos_frequency_comparison": frequency_df,
        "extended_oos_candidate_results": candidate_results_df,
        "data_expansion_quality_report": data_quality,
        "extended_oos_readiness_report": report,
    }


def load_extended_oos_inputs(output_dir: Path, config: ScoringConfig) -> dict[str, object]:
    files = {
        "paper_readiness_report": "paper_readiness_report.json",
        "paper_readiness_summary": "paper_readiness_summary.csv",
        "paper_readiness_gate": "paper_readiness_gate.csv",
        "candidate_stress_test_results": "candidate_stress_test_results.csv",
        "risk_controlled_portfolio_summary": "risk_controlled_portfolio_summary.csv",
        "ranking_strategy_topn": "ranking_strategy_topn.csv",
        "ranking_strategy_validation_detail": "ranking_strategy_validation_detail.csv",
        "historical_replay_scores": "historical_replay_scores.csv",
        "historical_score_return_detail": "historical_score_return_detail.csv",
        "point_in_time_report": "point_in_time_report.json",
    }
    loaded: dict[str, object] = {}
    for key, name in files.items():
        path = output_dir / name
        if not path.exists():
            loaded[key] = pd.DataFrame() if name.endswith(".csv") else {}
            continue
        if name.endswith(".csv"):
            loaded[key] = pd.read_csv(path)
        else:
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))

    benchmark_path = config.benchmark_dir / f"{config.benchmark}.csv"
    if benchmark_path.exists():
        loaded["benchmark_prices"] = pd.read_csv(benchmark_path)
    else:
        loaded["benchmark_prices"] = pd.DataFrame()
    return loaded


def update_extended_oos_validation(config: ScoringConfig, generated_at: str) -> dict[str, Path]:
    validation = config.extended_oos_validation
    if not validation.enabled:
        return {}

    output_dir = config.output_dir
    paths = {
        "extended_oos_summary": output_dir / validation.output_summary_file,
        "extended_oos_frequency_comparison": output_dir / validation.output_frequency_comparison_file,
        "extended_oos_candidate_results": output_dir / validation.output_candidate_results_file,
        "data_expansion_quality_report": output_dir / validation.output_data_quality_report_file,
        "extended_oos_readiness_report": output_dir / validation.output_readiness_report_file,
    }

    try:
        inputs = load_extended_oos_inputs(output_dir, config)
        results = run_extended_oos_validation(
            config=config,
            validation_config=validation,
            inputs=inputs,
            generated_at=generated_at,
        )
        write_extended_oos_summary(paths["extended_oos_summary"], results["extended_oos_summary"])
        write_frequency_comparison(paths["extended_oos_frequency_comparison"], results["extended_oos_frequency_comparison"])
        write_candidate_results(paths["extended_oos_candidate_results"], results["extended_oos_candidate_results"])
        write_data_quality_report(paths["data_expansion_quality_report"], results["data_expansion_quality_report"])
        write_readiness_report(paths["extended_oos_readiness_report"], results["extended_oos_readiness_report"])
        return paths
    except Exception as exc:
        error_report = build_extended_oos_readiness_report(
            generated_at=generated_at,
            summary_df=_empty_summary_frame(),
            frequency_df=_empty_frequency_frame(),
            candidate_results_df=_empty_candidate_results_frame(),
            data_quality={"error_type": type(exc).__name__, "error_message": str(exc)},
            paper_gate_df=pd.DataFrame(),
            config=validation,
        )
        error_report["status"] = "ERROR"
        error_report["error_type"] = type(exc).__name__
        error_report["error_message"] = str(exc)
        write_extended_oos_summary(paths["extended_oos_summary"], _empty_summary_frame())
        write_frequency_comparison(paths["extended_oos_frequency_comparison"], _empty_frequency_frame())
        write_candidate_results(paths["extended_oos_candidate_results"], _empty_candidate_results_frame())
        write_data_quality_report(
            paths["data_expansion_quality_report"],
            {"generated_at": generated_at, "status": "ERROR", "error_message": str(exc)},
        )
        write_readiness_report(paths["extended_oos_readiness_report"], error_report)
        return paths


def write_extended_oos_summary(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_summary_frame()).to_csv(path, index=False)
    return path


def write_frequency_comparison(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_frequency_frame()).to_csv(path, index=False)
    return path


def write_candidate_results(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_candidate_results_frame()).to_csv(path, index=False)
    return path


def write_data_quality_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
    return path


def write_readiness_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
    return path


def _friction_sensitivity_rows(
    *,
    topn_df: pd.DataFrame,
    spec: dict[str, object],
    config: ExtendedOosValidationConfig,
    generated_at: str,
    candidate_name: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if topn_df.empty:
        return rows
    model = str(spec["ranking_model"])
    horizon = int(spec["horizon_days"])
    top_n = int(spec["top_n"])
    base = topn_df[
        (topn_df["ranking_model"] == model)
        & (topn_df["horizon_days"] == horizon)
        & (topn_df["top_n"] == top_n)
        & (topn_df["cost_bps"] == 50)
        & (pd.to_datetime(topn_df["run_date"], errors="coerce") >= pd.Timestamp("2024-01-01"))
    ]
    if base.empty:
        return rows
    base_excess = pd.to_numeric(base["basket_excess_return_after_cost"], errors="coerce").mean()
    for cost_bps in config.additional_cost_bps_values:
        subset = topn_df[
            (topn_df["ranking_model"] == model)
            & (topn_df["horizon_days"] == horizon)
            & (topn_df["top_n"] == top_n)
            & (topn_df["cost_bps"] == cost_bps)
            & (pd.to_datetime(topn_df["run_date"], errors="coerce") >= pd.Timestamp("2024-01-01"))
        ]
        if subset.empty:
            adjusted = _apply_extra_cost(base_excess, cost_bps, base_cost=50)
            excess = adjusted
        else:
            completed = subset[subset["validation_status"].astype(str) == VALIDATION_COMPLETED]
            excess = pd.to_numeric(completed["basket_excess_return_after_cost"], errors="coerce").mean()
        excess_val = _float_or_none(excess)
        rows.append(
            _result_row(
                generated_at,
                candidate_name,
                f"friction_{cost_bps}bps",
                "average_excess_after_cost",
                excess_val,
                0.0,
                "pass" if excess_val is not None and excess_val > 0 else "fail",
                f"Fixed bps friction sensitivity at {cost_bps} bps (not live execution).",
            )
        )
    return rows


def _apply_extra_cost(base_excess: object, target_cost: int, *, base_cost: int) -> float | None:
    val = _float_or_none(base_excess)
    if val is None:
        return None
    extra = max(0, target_cost - base_cost)
    return val - (2.0 * extra / 10_000.0)


def _frequency_consistency_row(
    *,
    generated_at: str,
    candidate_name: str,
    summary_df: pd.DataFrame,
    oos_definition: str,
) -> dict[str, object]:
    subset = summary_df[
        (summary_df["candidate_name"] == candidate_name) & (summary_df["oos_definition"] == oos_definition)
    ]
    monthly = subset[subset["replay_frequency"] == "monthly"]
    weekly = subset[subset["replay_frequency"] == "weekly"]
    monthly_excess = _float_or_none(monthly.iloc[0].get("excess_total_return")) if not monthly.empty else None
    weekly_excess = _float_or_none(weekly.iloc[0].get("excess_total_return")) if not weekly.empty else None
    if monthly_excess is None or weekly_excess is None:
        outcome = "caution"
        note = "Insufficient frequency comparison evidence."
    elif abs(monthly_excess - weekly_excess) <= max(0.05, abs(monthly_excess) * 0.5):
        outcome = "pass"
        note = "Weekly observable returns remain broadly aligned with monthly on overlapping dates."
    else:
        outcome = "warning"
        note = "Weekly schedule diverges from monthly; treat weekly as sensitivity only."
    return _result_row(
        generated_at,
        candidate_name,
        "frequency_consistency",
        "monthly_vs_weekly_excess_gap",
        None if monthly_excess is None or weekly_excess is None else abs(monthly_excess - weekly_excess),
        0.05,
        outcome,
        note,
    )


def _unknown_sector_share(
    topn_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    ranking_model: str,
    horizon_days: int,
    top_n: int,
    sector_map: dict[str, str],
) -> float | None:
    if detail_df.empty:
        return None
    subset = detail_df[
        (detail_df["ranking_model"] == ranking_model) & (detail_df["horizon_days"] == horizon_days)
    ]
    if subset.empty:
        return None
    tickers = subset["ticker"].astype(str).str.upper().unique()
    if len(tickers) == 0:
        return None
    unknown = sum(1 for ticker in tickers if sector_map.get(ticker, "unknown") == "unknown")
    return unknown / len(tickers)


def _scan_market_data(data_dir: Path, tickers: list[str], stale_after_days: int) -> dict[str, object]:
    starts: list[pd.Timestamp] = []
    ends: list[pd.Timestamp] = []
    missing: list[str] = []
    stale: list[str] = []
    for ticker in tickers:
        path = data_dir / f"{ticker}.csv"
        if not path.exists():
            missing.append(ticker)
            continue
        try:
            frame = pd.read_csv(path, usecols=["Date"])
        except (ValueError, KeyError):
            frame = pd.read_csv(path)
            if "Date" not in frame.columns:
                missing.append(ticker)
                continue
        dates = pd.to_datetime(frame["Date"], errors="coerce").dropna()
        if dates.empty:
            missing.append(ticker)
            continue
        starts.append(dates.min())
        ends.append(dates.max())
        if (pd.Timestamp.now().normalize() - pd.Timestamp(dates.max()).normalize()).days > stale_after_days:
            stale.append(ticker)
    trading_dates = pd.DatetimeIndex([])
    if ends:
        benchmark_end = max(ends)
    else:
        benchmark_end = pd.Timestamp.now().normalize()
    if starts:
        replay_start = min(starts)
        market_start = min(starts).date().isoformat()
        market_end = max(ends).date().isoformat()
    else:
        replay_start = pd.Timestamp("2022-01-01")
        market_start = None
        market_end = None
    return {
        "market_start": market_start,
        "market_end": market_end,
        "data_end": benchmark_end,
        "replay_start": replay_start,
        "trading_dates": trading_dates,
        "missing_tickers": missing,
        "stale_tickers": stale,
    }


def _scan_benchmark_data(benchmark_dir: Path, benchmark: str) -> dict[str, object]:
    path = benchmark_dir / f"{benchmark}.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if "Date" not in frame.columns:
        return {}
    dates = pd.to_datetime(frame["Date"], errors="coerce").dropna()
    if dates.empty:
        return {}
    return {"start_date": dates.min().date().isoformat(), "end_date": dates.max().date().isoformat()}


def _load_universe_tickers(config: ScoringConfig) -> list[str]:
    if config.ticker_file and config.ticker_file.exists():
        tickers = [
            line.strip().upper()
            for line in config.ticker_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        return tickers
    return []


def _recommended_data_actions(blockers: list[str], unknown_share: float) -> list[str]:
    actions: list[str] = []
    if "SECTOR_MAPPING_GAPS" in blockers or unknown_share >= 0.10:
        actions.append("Expand ticker_categories.csv coverage for universe tickers.")
    if "MISSING_MARKET_DATA" in blockers:
        actions.append("Fill missing local market-data files before expanding replay history.")
    if "STALE_MARKET_DATA" in blockers:
        actions.append("Refresh stale ticker price history to extend OOS windows safely.")
    if "PIT_LOCAL_SNAPSHOT" in blockers:
        actions.append("Add historical membership data or document accepted PIT research risk.")
    if not actions:
        actions.append("Continue monthly OOS monitoring; optional weekly rescore remains future work.")
    return actions


def _paper_readiness_gate_update(
    summary_df: pd.DataFrame,
    candidate_results_df: pd.DataFrame,
    data_quality: dict[str, object],
    config: ExtendedOosValidationConfig,
    paper_gate_df: pd.DataFrame,
) -> list[dict[str, object]]:
    max_monthly_2024 = 0
    if not summary_df.empty:
        subset = summary_df[
            (summary_df["oos_definition"] == "oos_2024_plus") & (summary_df["replay_frequency"] == "monthly")
        ]
        if not subset.empty:
            max_monthly_2024 = int(
                pd.to_numeric(subset["completed_oos_rebalances"], errors="coerce").max() or 0
            )
    oos_gate = "WATCH" if max_monthly_2024 >= config.min_oos_rebalances_for_paper else "BLOCKED"
    paper_gate = "WATCH"
    if oos_gate == "BLOCKED":
        paper_gate = "BLOCKED"
    pit_gate = "BLOCKED" if "PIT_LOCAL_SNAPSHOT" in (data_quality.get("data_quality_blockers") or []) else "WATCH"
    friction_gate = "BLOCKED"
    fail_friction = 0
    if not candidate_results_df.empty:
        friction = candidate_results_df[candidate_results_df["test_name"].astype(str).str.startswith("friction_")]
        fail_friction = int((friction["pass_fail"] == "fail").sum())
    updates = [
        {
            "gate_name": "oos_sufficiency_gate",
            "previous_status": _gate_status(paper_gate_df, "oos_sufficiency_gate"),
            "updated_status": oos_gate,
            "evidence": f"Best oos_2024_plus monthly completed={max_monthly_2024}.",
        },
        {
            "gate_name": "paper_trading_gate",
            "previous_status": _gate_status(paper_gate_df, "paper_trading_gate"),
            "updated_status": paper_gate,
            "evidence": "Paper remains blocked unless OOS, drawdown, PIT, and friction gates align.",
        },
        {
            "gate_name": "pit_survivorship_gate",
            "previous_status": _gate_status(paper_gate_df, "pit_survivorship_gate"),
            "updated_status": pit_gate,
            "evidence": str(data_quality.get("pit_survivorship_status", "unknown")),
        },
        {
            "gate_name": "execution_friction_gate",
            "previous_status": _gate_status(paper_gate_df, "execution_friction_gate"),
            "updated_status": friction_gate,
            "evidence": f"Friction sensitivity fail count={fail_friction}; fixed bps only.",
        },
        {
            "gate_name": "scoring_model_change_gate",
            "previous_status": _gate_status(paper_gate_df, "scoring_model_change_gate"),
            "updated_status": "BLOCKED",
            "evidence": "Production scoring change remains blocked.",
        },
        {
            "gate_name": "live_trading_gate",
            "previous_status": _gate_status(paper_gate_df, "live_trading_gate"),
            "updated_status": "BLOCKED",
            "evidence": "No live-stage evidence.",
        },
    ]
    return updates


def _gate_status(gate_df: pd.DataFrame, gate_name: str) -> str:
    if gate_df.empty or "gate_name" not in gate_df.columns:
        return "UNKNOWN"
    match = gate_df[gate_df["gate_name"] == gate_name]
    if match.empty:
        return "UNKNOWN"
    return str(match.iloc[0].get("gate_status", "UNKNOWN"))


def _strongest_candidate(summary_df: pd.DataFrame, candidate_results_df: pd.DataFrame) -> str | None:
    if summary_df.empty:
        return None
    monthly = summary_df[
        (summary_df["oos_definition"] == "oos_2024_plus") & (summary_df["replay_frequency"] == "monthly")
    ].copy()
    if monthly.empty:
        return None
    monthly["_rdd"] = pd.to_numeric(monthly["return_to_drawdown_ratio"], errors="coerce")
    monthly = monthly.sort_values("_rdd", ascending=False, kind="mergesort")
    return str(monthly.iloc[0]["candidate_name"])


def _rejected_candidates(candidate_results_df: pd.DataFrame) -> list[str]:
    if candidate_results_df.empty:
        return []
    rejected: set[str] = set()
    for candidate_name, group in candidate_results_df.groupby("candidate_name"):
        fails = int((group["pass_fail"] == "fail").sum())
        if fails >= 4:
            rejected.add(str(candidate_name))
    return sorted(rejected)


def _overall_verdict(
    summary_df: pd.DataFrame,
    candidate_results_df: pd.DataFrame,
    data_quality: dict[str, object],
    strongest: str | None,
) -> str:
    if summary_df.empty:
        return "STILL_INSUFFICIENT_EVIDENCE"
    monthly_2024 = summary_df[
        (summary_df["oos_definition"] == "oos_2024_plus") & (summary_df["replay_frequency"] == "monthly")
    ]
    max_completed = int(pd.to_numeric(monthly_2024["completed_oos_rebalances"], errors="coerce").max() or 0)
    pit_blocked = "PIT_LOCAL_SNAPSHOT" in (data_quality.get("data_quality_blockers") or [])
    if strongest and max_completed >= 24 and not pit_blocked:
        top = monthly_2024[monthly_2024["candidate_name"] == strongest]
        if not top.empty:
            dd = _float_or_none(top.iloc[0].get("max_drawdown"))
            excess = _float_or_none(top.iloc[0].get("excess_total_return"))
            if dd is not None and dd > -0.35 and excess is not None and excess > 0:
                return "CANDIDATE_READY_FOR_MANUAL_DRY_RUN_DESIGN"
    if max_completed >= 24:
        return "EVIDENCE_IMPROVED_NOT_PAPER_READY"
    if not _rejected_candidates(candidate_results_df):
        return "STILL_INSUFFICIENT_EVIDENCE"
    return "CANDIDATES_REJECTED_FOR_NOW"


def _recommended_next_step(verdict: str) -> str:
    if verdict == "CANDIDATE_READY_FOR_MANUAL_DRY_RUN_DESIGN":
        return "Candidate Portfolio Monitoring Dry-Run Design"
    if verdict == "EVIDENCE_IMPROVED_NOT_PAPER_READY":
        return "Manual Dry-Run Design + PIT/Sector Data Expansion"
    return "Extended OOS + Data Quality Expansion"


def _minimum_still_missing(gate_update: list[dict[str, object]], data_quality: dict[str, object]) -> list[str]:
    missing = [
        "Drawdown governance and friction realism remain required before any paper discussion.",
        "PIT/survivorship limitation must be reduced or explicitly accepted.",
    ]
    if "PIT_LOCAL_SNAPSHOT" in (data_quality.get("data_quality_blockers") or []):
        missing.append("Historical membership / PIT universe data not yet available.")
    for gate in gate_update:
        if gate.get("updated_status") == "BLOCKED":
            missing.append(f"{gate['gate_name']} remains blocked.")
    return list(dict.fromkeys(missing))


def _oos_expansion_findings(summary_df: pd.DataFrame) -> list[str]:
    if summary_df.empty:
        return ["No extended OOS summary loaded."]
    findings: list[str] = []
    for oos_definition in summary_df["oos_definition"].dropna().unique():
        subset = summary_df[
            (summary_df["oos_definition"] == oos_definition) & (summary_df["replay_frequency"] == "monthly")
        ]
        if subset.empty:
            continue
        best = subset.sort_values("completed_oos_rebalances", ascending=False).iloc[0]
        findings.append(
            f"{oos_definition} monthly: best completed_oos_rebalances="
            f"{best['completed_oos_rebalances']} ({best['candidate_name']})."
        )
    return findings


def _frequency_findings(frequency_df: pd.DataFrame) -> list[str]:
    if frequency_df.empty:
        return ["No frequency comparison loaded."]
    findings: list[str] = []
    for candidate_name, group in frequency_df.groupby("candidate_name"):
        monthly = group[group["replay_frequency"] == "monthly"]
        weekly = group[group["replay_frequency"] == "weekly"]
        if monthly.empty or weekly.empty:
            continue
        m_count = int(monthly.iloc[0].get("completed_oos_rebalances") or 0)
        w_count = int(weekly.iloc[0].get("completed_oos_rebalances") or 0)
        findings.append(
            f"{candidate_name}: monthly completed={m_count}, weekly observable={w_count}; "
            f"{weekly.iloc[0]['signal_stability_note']}"
        )
    return findings


def _data_quality_findings(data_quality: dict[str, object]) -> list[str]:
    return [
        f"Ticker coverage mapped={data_quality.get('ticker_categories_coverage_rate')}.",
        f"Missing market data tickers={len(data_quality.get('missing_market_data_tickers') or [])}.",
        f"Stale market data tickers={len(data_quality.get('stale_market_data_tickers') or [])}.",
    ]


def _sector_findings(data_quality: dict[str, object]) -> list[str]:
    return [
        f"Unknown sector share={data_quality.get('unknown_sector_share')} "
        f"(count={data_quality.get('unknown_sector_count')})."
    ]


def _pit_findings(data_quality: dict[str, object]) -> list[str]:
    return [
        f"PIT/survivorship status={data_quality.get('pit_survivorship_status')}.",
        f"Blockers={data_quality.get('data_quality_blockers')}.",
    ]


def _friction_findings(candidate_results_df: pd.DataFrame) -> list[str]:
    if candidate_results_df.empty:
        return ["No friction sensitivity results loaded."]
    friction = candidate_results_df[candidate_results_df["test_name"].astype(str).str.startswith("friction_")]
    findings: list[str] = []
    for candidate_name, group in friction.groupby("candidate_name"):
        fails = group[group["pass_fail"] == "fail"]["test_name"].tolist()
        if fails:
            findings.append(f"{candidate_name} fails at: {', '.join(str(item) for item in fails)}.")
        else:
            findings.append(f"{candidate_name} remains positive across tested bps levels.")
    return findings


def _readiness_impact(*, completed: int, min_required: int, frequency: str, oos_definition: str) -> str:
    if frequency != "monthly":
        return "SENSITIVITY_ONLY"
    if completed >= min_required:
        return "OOS_THRESHOLD_MET"
    if oos_definition == "oos_2024_plus" and completed >= min_required - 2:
        return "NEAR_OOS_THRESHOLD"
    return "BELOW_OOS_THRESHOLD"


def _signal_stability_note(
    *,
    frequency: str,
    completed: int,
    excess: float | None,
    monthly_excess: float | None,
) -> str:
    if frequency == "monthly":
        return "Primary decision frequency; uses observable monthly replay baskets."
    if frequency in {"weekly", "biweekly"}:
        return (
            f"Higher-frequency schedule observable completed={completed}; "
            "overlap inflation risk — not weighted equally to monthly."
        )
    if excess is not None and monthly_excess is not None:
        gap = abs(excess - monthly_excess)
        return f"Excess gap vs monthly={gap:.4f}; use as robustness sensitivity only."
    return "Frequency sensitivity row; monthly remains primary evidence."


def _result_row(
    generated_at: str,
    candidate_name: str,
    test_name: str,
    metric_name: str,
    metric_value: object,
    threshold_value: object,
    pass_fail: str,
    diagnostic_note: str,
) -> dict[str, object]:
    return {
        "generated_at": generated_at,
        "candidate_name": candidate_name,
        "test_name": test_name,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "threshold_value": threshold_value,
        "pass_fail": pass_fail,
        "diagnostic_note": diagnostic_note,
    }


def _float_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _inputs_are_empty(inputs: dict[str, object]) -> bool:
    for value in inputs.values():
        if isinstance(value, pd.DataFrame) and not value.empty:
            return False
        if isinstance(value, dict) and value:
            return False
    return True


def _as_dataframe(value: object) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    return pd.DataFrame()


def _empty_summary_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SUMMARY_COLUMNS)


def _empty_frequency_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=FREQUENCY_COLUMNS)


def _empty_candidate_results_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=CANDIDATE_RESULT_COLUMNS)


def _sanitize_report_extended(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _sanitize_report_extended(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_report_extended(item) for item in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return _sanitize_report(value)
