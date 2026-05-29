from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .benchmark_context import build_benchmark_context
from .config import HistoricalScoreReplayConfig, ScoringConfig
from .factors import build_factor_table
from .forward_shadow import TRACKING_INSUFFICIENT, _build_outcome_row
from .label_engine import add_labels
from .normalizer import add_normalized_factor_scores
from .score_return_validation import (
    INTERPRETATION_GUARDRAILS,
    VALIDATION_COMPLETED,
    VALIDATION_INSUFFICIENT,
    VALIDATION_PENDING,
    ScoreReturnValidationConfig,
    build_correlation_summary,
    build_topn_portfolio_validation,
    build_validation_detail,
    build_validation_summary,
    write_validation_detail,
    write_validation_report,
    write_validation_summary,
    write_topn_portfolio_validation,
    _empty_detail_frame,
    _empty_summary_frame,
    _empty_topn_frame,
    _map_outcome_status,
    _sanitize_report,
    _summary_subset,
    _topn_report_summary,
)
from .scoring_engine import calculate_final_scores

REPLAY_SCORE_COLUMNS = [
    "replay_date",
    "generated_at",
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
    "model_version",
]

REPLAY_DEDUP_KEYS = ["replay_date", "universe", "benchmark", "ticker"]

HISTORICAL_LIMITATIONS = [
    "Historical replay re-scores past dates using only data available on each replay date.",
    "Universe membership is a local snapshot; historical index membership is not reconstructed.",
    "Survivorship and point-in-time fundamental limitations still apply.",
    "Pending horizons remain incomplete until sufficient future market data exists.",
    "Top-N baskets use equal-weight completed observations only.",
    "Transaction cost sensitivity applies a simplified round-trip bps deduction.",
    "Replay validation does not change scoring logic or label thresholds.",
]

HISTORICAL_GUARDRAILS = list(INTERPRETATION_GUARDRAILS) + [
    "Replay evidence is descriptive validation, not a performance guarantee.",
    "Recent replay dates may have many pending forward horizons.",
]


def clip_dataframe_to_date(df: pd.DataFrame, replay_date: str) -> pd.DataFrame:
    if df.empty or "Date" not in df.columns:
        return df.copy()
    cutoff = pd.Timestamp(replay_date).normalize()
    clipped = df[pd.to_datetime(df["Date"]).dt.normalize() <= cutoff].copy()
    return clipped.reset_index(drop=True)


def clip_market_data_to_date(
    market_data: dict[str, pd.DataFrame],
    replay_date: str,
) -> dict[str, pd.DataFrame]:
    return {ticker: clip_dataframe_to_date(df, replay_date) for ticker, df in market_data.items()}


def get_trading_dates(benchmark_df: pd.DataFrame) -> pd.DatetimeIndex:
    if benchmark_df.empty or "Date" not in benchmark_df.columns:
        return pd.DatetimeIndex([])
    dates = pd.to_datetime(benchmark_df["Date"]).dt.normalize().drop_duplicates().sort_values()
    return pd.DatetimeIndex(dates)


def resolve_trading_date(target: pd.Timestamp, trading_dates: pd.DatetimeIndex) -> str:
    normalized = pd.Timestamp(target).normalize()
    if normalized in trading_dates:
        return normalized.date().isoformat()
    prior = trading_dates[trading_dates <= normalized]
    if prior.empty:
        return trading_dates[0].date().isoformat()
    return prior[-1].date().isoformat()


def find_replay_bounds(
    trading_dates: pd.DatetimeIndex,
    config: ScoringConfig,
    replay_config: HistoricalScoreReplayConfig,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    if trading_dates.empty:
        return None, None

    warmup = max(config.min_history_days, config.trend_window) + 1
    if len(trading_dates) <= warmup:
        return None, None

    earliest = trading_dates[warmup]
    latest = trading_dates[-1]

    if replay_config.start_date:
        requested = pd.Timestamp(replay_config.start_date).normalize()
        on_or_after = trading_dates[trading_dates >= requested]
        if not on_or_after.empty:
            earliest = max(earliest, on_or_after[0])

    if replay_config.end_date:
        requested_end = pd.Timestamp(replay_config.end_date).normalize()
        on_or_before = trading_dates[trading_dates <= requested_end]
        if on_or_before.empty:
            return None, None
        latest = min(latest, on_or_before[-1])

    if earliest > latest:
        return None, None
    return earliest, latest


def select_replay_dates(
    trading_dates: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    frequency: str,
) -> list[str]:
    mask = (trading_dates >= start) & (trading_dates <= end)
    dates = trading_dates[mask]
    if dates.empty:
        return []

    frequency_key = frequency.upper()
    if frequency_key in {"M", "ME", "MS", "MONTHLY"}:
        series = pd.Series(dates, index=dates)
        candidates = pd.DatetimeIndex(series.groupby(dates.to_period("M")).max().values)
    elif frequency_key in {"W", "WEEKLY"}:
        series = pd.Series(dates, index=dates)
        candidates = pd.DatetimeIndex(series.groupby(dates.to_period("W")).max().values)
    else:
        candidates = dates

    resolved = [resolve_trading_date(candidate, trading_dates) for candidate in candidates]
    return sorted(dict.fromkeys(resolved))


FACTOR_NUMERIC_COLUMNS = [
    "momentum_20",
    "momentum_60",
    "benchmark_momentum_20",
    "benchmark_momentum_60",
    "relative_momentum_20",
    "relative_momentum_60",
    "volatility_20",
    "avg_volume_20",
    "distance_trend_ma",
    "pullback_5",
]


def _prepare_factor_frame(factor_df: pd.DataFrame) -> pd.DataFrame:
    out = factor_df.copy()
    for column in FACTOR_NUMERIC_COLUMNS:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def score_at_replay_date(
    replay_date: str,
    market_data: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    config: ScoringConfig,
    generated_at: str,
) -> pd.DataFrame:
    clipped_market = clip_market_data_to_date(market_data, replay_date)
    clipped_benchmark = clip_dataframe_to_date(benchmark_df, replay_date)
    benchmark_context = build_benchmark_context(
        config.benchmark,
        clipped_benchmark,
        config.stale_after_days,
    )
    factor_df = build_factor_table(clipped_market, clipped_benchmark, config)
    factor_df = _prepare_factor_frame(factor_df)
    normalized_df = add_normalized_factor_scores(factor_df)
    scored_df = calculate_final_scores(normalized_df, config, benchmark_context)
    scored_df = add_labels(scored_df, config)
    scored_df["replay_date"] = replay_date
    scored_df["generated_at"] = generated_at
    scored_df["universe"] = config.universe
    scored_df["universe_display_name"] = config.universe_display_name or config.universe
    scored_df["universe_note"] = config.universe_note
    scored_df["benchmark"] = config.benchmark
    scored_df["model_version"] = config.model_version
    scored_df["warning_count"] = scored_df["data_warnings"].apply(lambda warnings: len(warnings or []))
    return scored_df


def build_replay_scores(
    config: ScoringConfig,
    replay_config: HistoricalScoreReplayConfig,
    market_data: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    trading_dates = get_trading_dates(benchmark_df)
    bounds = find_replay_bounds(trading_dates, config, replay_config)
    if bounds[0] is None or bounds[1] is None:
        return _empty_replay_scores_frame()

    earliest, latest = bounds
    replay_dates = select_replay_dates(trading_dates, earliest, latest, replay_config.frequency)
    if not replay_dates:
        return _empty_replay_scores_frame()

    frames: list[pd.DataFrame] = []
    for replay_date in replay_dates:
        frames.append(
            score_at_replay_date(
                replay_date,
                market_data,
                benchmark_df,
                config,
                generated_at,
            )
        )

    combined = pd.concat(frames, ignore_index=True)
    return normalize_replay_scores(combined)


def normalize_replay_scores(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df is None or scores_df.empty:
        return _empty_replay_scores_frame()

    out = scores_df.copy()
    for column in REPLAY_SCORE_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out.sort_values(
        ["replay_date", "universe", "benchmark", "ticker", "final_score", "generated_at"],
        ascending=[True, True, True, True, False, False],
        kind="mergesort",
    )
    out = out.drop_duplicates(subset=REPLAY_DEDUP_KEYS, keep="first")
    return out[REPLAY_SCORE_COLUMNS].sort_values(["replay_date", "ticker"], kind="mergesort").reset_index(drop=True)


def replay_scores_to_history(scores_df: pd.DataFrame) -> pd.DataFrame:
    if scores_df is None or scores_df.empty:
        return pd.DataFrame()

    history = scores_df.copy()
    history["run_date"] = history["replay_date"]
    return history


def build_replay_validation_detail(
    replay_scores_df: pd.DataFrame,
    market_data: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    horizons: tuple[int, ...],
    generated_at: str,
) -> pd.DataFrame:
    history = replay_scores_to_history(replay_scores_df)
    return build_validation_detail(
        outcomes_df=pd.DataFrame(),
        score_history_df=history,
        market_data=market_data,
        benchmark_df=benchmark_df,
        horizons=horizons,
        generated_at=generated_at,
    )


def _validation_adapter(replay_config: HistoricalScoreReplayConfig) -> ScoreReturnValidationConfig:
    return ScoreReturnValidationConfig(
        enabled=True,
        horizons=replay_config.horizons,
        top_n_values=replay_config.top_n_values,
        cost_bps_values=replay_config.cost_bps_values,
    )


def build_historical_replay_report(
    detail_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    generated_at: str,
    replay_config: HistoricalScoreReplayConfig,
    replay_dates: list[str],
    ticker_count: int,
) -> dict[str, object]:
    frame = detail_df if detail_df is not None and not detail_df.empty else _empty_detail_frame()
    status = frame["validation_status"].astype(str) if not frame.empty else pd.Series(dtype=str)
    validation_cfg = _validation_adapter(replay_config)

    correlation_summary = build_correlation_summary(frame)
    topn_summary = _topn_report_summary(topn_df)
    label_summary = _summary_subset(summary_df, "label")
    score_bucket_summary = _summary_subset(summary_df, "score_bucket")
    transaction_cost_summary = _transaction_cost_summary(topn_df)

    report: dict[str, object] = {
        "generated_at": generated_at,
        "status": "SUCCESS",
        "replay_start_date": replay_dates[0] if replay_dates else None,
        "replay_end_date": replay_dates[-1] if replay_dates else None,
        "replay_frequency": replay_config.frequency,
        "replay_date_count": len(replay_dates),
        "ticker_count": ticker_count,
        "horizons": list(replay_config.horizons),
        "cost_bps_values": list(replay_config.cost_bps_values),
        "total_observations": int(len(frame)),
        "completed_observation_count": int((status == VALIDATION_COMPLETED).sum()) if not frame.empty else 0,
        "pending_observation_count": int((status == VALIDATION_PENDING).sum()) if not frame.empty else 0,
        "insufficient_count": int((status == VALIDATION_INSUFFICIENT).sum()) if not frame.empty else 0,
        "topn_summary": topn_summary,
        "label_summary": label_summary,
        "score_bucket_summary": score_bucket_summary,
        "correlation_summary": correlation_summary,
        "transaction_cost_summary": transaction_cost_summary,
        "best_findings": _best_findings(summary_df, topn_df, correlation_summary),
        "worst_findings": _worst_findings(summary_df, topn_df, correlation_summary),
        "overall_assessment": _overall_assessment(frame, summary_df, correlation_summary),
        "limitations": list(HISTORICAL_LIMITATIONS),
        "interpretation_guardrails": list(HISTORICAL_GUARDRAILS),
    }
    _ = validation_cfg
    return report


def _transaction_cost_summary(topn_df: pd.DataFrame) -> list[dict[str, object]]:
    if topn_df is None or topn_df.empty:
        return []

    frame = topn_df.copy()
    rows: list[dict[str, object]] = []
    for (horizon, top_n), group in frame.groupby(["horizon_days", "top_n"], sort=True):
        subset = group[group["validation_status"] == "COMPLETED"]
        if subset.empty:
            continue
        for cost_bps in sorted(subset["cost_bps"].dropna().unique()):
            cost_rows = subset[subset["cost_bps"] == cost_bps]
            if cost_rows.empty:
                continue
            rows.append(
                {
                    "horizon_days": int(horizon),
                    "top_n": int(top_n),
                    "cost_bps": int(cost_bps),
                    "observation_count": int(len(cost_rows)),
                    "average_basket_excess_after_cost": float(
                        pd.to_numeric(cost_rows["basket_excess_return_after_cost"], errors="coerce").mean()
                    ),
                    "median_basket_excess_after_cost": float(
                        pd.to_numeric(cost_rows["basket_excess_return_after_cost"], errors="coerce").median()
                    ),
                }
            )
    return rows


def _best_findings(
    summary_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    correlation_summary: list[dict[str, object]],
) -> list[str]:
    findings: list[str] = []
    if summary_df is not None and not summary_df.empty:
        buckets = summary_df[summary_df["group_type"] == "score_bucket"]
        for horizon in sorted(buckets["horizon_days"].dropna().unique()):
            horizon_buckets = buckets[buckets["horizon_days"] == horizon]
            completed = horizon_buckets[horizon_buckets["completed_count"].fillna(0).astype(int) > 0]
            if completed.empty:
                continue
            top_bucket = completed.loc[completed["average_excess_forward_return"].idxmax()]
            if pd.notna(top_bucket["average_excess_forward_return"]) and float(top_bucket["average_excess_forward_return"]) > 0:
                findings.append(
                    f"Horizon {int(horizon)}d: score bucket {top_bucket['group_name']} shows positive average excess return in completed sample."
                )

    if topn_df is not None and not topn_df.empty:
        completed_topn = topn_df[
            (topn_df["validation_status"] == "COMPLETED") & (topn_df["cost_bps"] == 0)
        ]
        if not completed_topn.empty:
            best = completed_topn.loc[completed_topn["basket_excess_forward_return"].idxmax()]
            if pd.notna(best["basket_excess_forward_return"]) and float(best["basket_excess_forward_return"]) > 0:
                findings.append(
                    f"Top-{int(best['top_n'])} basket at horizon {int(best['horizon_days'])}d shows positive equal-weight excess return before costs."
                )

    for row in correlation_summary:
        pearson = row.get("pearson_score_forward_return")
        if pearson is not None and not pd.isna(pearson) and float(pearson) > 0.05:
            findings.append(
                f"Horizon {row['horizon_days']}d: modest positive Pearson correlation between score and forward return."
            )

    if not findings:
        findings.append("No clearly favorable replay pattern identified in the completed sample.")
    return findings


def _worst_findings(
    summary_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    correlation_summary: list[dict[str, object]],
) -> list[str]:
    findings: list[str] = []
    if summary_df is not None and not summary_df.empty:
        labels = summary_df[summary_df["group_type"] == "label"]
        for horizon in sorted(labels["horizon_days"].dropna().unique()):
            horizon_labels = labels[labels["horizon_days"] == horizon]
            candidate = horizon_labels[horizon_labels["group_name"] == "Candidate"]
            avoid = horizon_labels[horizon_labels["group_name"] == "Avoid"]
            if candidate.empty or avoid.empty:
                continue
            cand_excess = pd.to_numeric(candidate.iloc[0]["average_excess_forward_return"], errors="coerce")
            avoid_excess = pd.to_numeric(avoid.iloc[0]["average_excess_forward_return"], errors="coerce")
            if pd.notna(cand_excess) and pd.notna(avoid_excess) and float(cand_excess) < float(avoid_excess):
                findings.append(
                    f"Horizon {int(horizon)}d: Candidate label average excess return is below Avoid in completed sample."
                )

        buckets = summary_df[summary_df["group_type"] == "score_bucket"]
        for horizon in sorted(buckets["horizon_days"].dropna().unique()):
            horizon_buckets = buckets[buckets["horizon_days"] == horizon]
            top = horizon_buckets[horizon_buckets["group_name"].astype(str).str.contains("top", case=False, na=False)]
            bottom = horizon_buckets[horizon_buckets["group_name"].astype(str).str.contains("bottom", case=False, na=False)]
            if top.empty or bottom.empty:
                continue
            top_excess = pd.to_numeric(top.iloc[0]["average_excess_forward_return"], errors="coerce")
            bottom_excess = pd.to_numeric(bottom.iloc[0]["average_excess_forward_return"], errors="coerce")
            if pd.notna(top_excess) and pd.notna(bottom_excess) and float(top_excess) < float(bottom_excess):
                findings.append(
                    f"Horizon {int(horizon)}d: higher score bucket underperforms lower score bucket on average excess return."
                )

    if topn_df is not None and not topn_df.empty:
        completed_topn = topn_df[
            (topn_df["validation_status"] == "COMPLETED") & (topn_df["cost_bps"] == 0)
        ]
        if not completed_topn.empty:
            grouped = (
                completed_topn.groupby(["horizon_days", "top_n"], as_index=False)["basket_excess_forward_return"]
                .mean()
            )
            negative = grouped[pd.to_numeric(grouped["basket_excess_forward_return"], errors="coerce") < 0]
            for _, row in negative.iterrows():
                findings.append(
                    f"Top-{int(row['top_n'])} basket at horizon {int(row['horizon_days'])}d trails benchmark on average equal-weight excess return."
                )

    for row in correlation_summary:
        pearson = row.get("pearson_score_forward_return")
        if pearson is not None and not pd.isna(pearson) and float(pearson) < -0.05:
            findings.append(
                f"Horizon {row['horizon_days']}d: negative Pearson correlation between score and forward return."
            )

    if not findings:
        findings.append("No clearly adverse replay pattern identified in the completed sample.")
    return findings


def _overall_assessment(
    detail_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    correlation_summary: list[dict[str, object]],
) -> str:
    if detail_df is None or detail_df.empty:
        return "Insufficient replay validation sample; no completed forward observations available."

    completed = int((detail_df["validation_status"] == VALIDATION_COMPLETED).sum())
    total = int(len(detail_df))
    if completed == 0:
        return "Replay snapshots were generated, but completed forward observations are not yet available."

    if completed < 30:
        return "Completed replay sample is limited; treat all summaries as preliminary validation evidence."

    positive_correlations = [
        row
        for row in correlation_summary
        if row.get("pearson_score_forward_return") is not None
        and not pd.isna(row.get("pearson_score_forward_return"))
        and float(row["pearson_score_forward_return"]) > 0
    ]
    if positive_correlations:
        return "Promising validation evidence appears in parts of the completed replay sample, but results remain sample-dependent."

    return "Completed replay sample does not show a consistent score-to-return relationship across horizons."


def write_replay_scores(path: Path, scores_df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = normalize_replay_scores(scores_df)
    out.to_csv(path, index=False)
    return path


def write_historical_replay_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report(report), indent=2), encoding="utf-8")
    return path


def update_historical_score_replay(
    config: ScoringConfig,
    generated_at: str,
    market_data: dict[str, pd.DataFrame] | None,
    benchmark_df: pd.DataFrame | None,
) -> dict[str, Path]:
    replay = config.historical_score_replay
    if not replay.enabled or market_data is None or benchmark_df is None:
        return {}

    output_dir = config.output_dir
    scores_path = output_dir / replay.output_replay_scores_file
    detail_path = output_dir / replay.output_validation_detail_file
    summary_path = output_dir / replay.output_validation_summary_file
    topn_path = output_dir / replay.output_topn_file
    report_path = output_dir / replay.output_report_file

    try:
        replay_scores = build_replay_scores(config, replay, market_data, benchmark_df, generated_at)
        write_replay_scores(scores_path, replay_scores)

        detail = build_replay_validation_detail(
            replay_scores,
            market_data,
            benchmark_df,
            replay.horizons,
            generated_at,
        )
        summary = build_validation_summary(detail, generated_at, replay.top_n_values)
        topn = build_topn_portfolio_validation(
            detail,
            generated_at,
            replay.top_n_values,
            replay.cost_bps_values,
        )

        replay_dates = sorted(replay_scores["replay_date"].dropna().unique().tolist()) if not replay_scores.empty else []
        report = build_historical_replay_report(
            detail,
            summary,
            topn,
            generated_at,
            replay,
            replay_dates,
            ticker_count=len(market_data),
        )
        write_validation_detail(detail_path, detail)
        write_validation_summary(summary_path, summary)
        write_topn_portfolio_validation(topn_path, topn)
        write_historical_replay_report(report_path, report)
        return {
            "historical_replay_scores": scores_path,
            "historical_score_return_detail": detail_path,
            "historical_score_return_summary": summary_path,
            "historical_topn_validation": topn_path,
            "historical_score_replay_report": report_path,
        }
    except Exception as exc:
        error_report = {
            "generated_at": generated_at,
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "limitations": list(HISTORICAL_LIMITATIONS),
            "interpretation_guardrails": list(HISTORICAL_GUARDRAILS),
        }
        write_historical_replay_report(report_path, error_report)
        write_replay_scores(scores_path, _empty_replay_scores_frame())
        write_validation_detail(detail_path, _empty_detail_frame())
        write_validation_summary(summary_path, _empty_summary_frame())
        write_topn_portfolio_validation(topn_path, _empty_topn_frame())
        return {
            "historical_replay_scores": scores_path,
            "historical_score_return_detail": detail_path,
            "historical_score_return_summary": summary_path,
            "historical_topn_validation": topn_path,
            "historical_score_replay_report": report_path,
        }


def _empty_replay_scores_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=REPLAY_SCORE_COLUMNS)


def outcome_status_for_replay_record(record: pd.Series, horizon_days: int, ticker_df: pd.DataFrame, benchmark_df: pd.DataFrame, generated_at: str) -> str:
    tracking_status = (
        TRACKING_INSUFFICIENT if str(record.get("label")) == "Insufficient Data" else "TRACKING"
    )
    registry_row = pd.Series({**record.to_dict(), "tracking_status": tracking_status})
    outcome = _build_outcome_row(
        record=registry_row,
        horizon_days=horizon_days,
        ticker_df=ticker_df,
        benchmark_prices=benchmark_df,
        outcome_generated_at=generated_at,
    )
    return _map_outcome_status(outcome)
