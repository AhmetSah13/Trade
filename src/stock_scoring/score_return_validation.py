from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import ScoreReturnValidationConfig, ScoringConfig
from .forward_shadow import (
    OUTCOME_COMPLETED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_MISSING_DATA,
    OUTCOME_PENDING,
    _build_outcome_row,
)
from .label_forward_summary import _completed_return_metrics, _sample_note

VALIDATION_DETAIL_COLUMNS = [
    "run_date",
    "universe",
    "benchmark",
    "ticker",
    "rank",
    "final_score",
    "label",
    "horizon_days",
    "entry_date",
    "outcome_date",
    "entry_close",
    "outcome_close",
    "benchmark_entry_close",
    "benchmark_outcome_close",
    "forward_return",
    "benchmark_forward_return",
    "excess_forward_return",
    "validation_status",
]

VALIDATION_SUMMARY_COLUMNS = [
    "generated_at",
    "universe",
    "benchmark",
    "horizon_days",
    "group_type",
    "group_name",
    "observation_count",
    "completed_count",
    "pending_count",
    "average_forward_return",
    "median_forward_return",
    "average_benchmark_forward_return",
    "median_benchmark_forward_return",
    "average_excess_forward_return",
    "median_excess_forward_return",
    "positive_forward_rate",
    "positive_excess_rate",
    "sample_note",
]

TOPN_PORTFOLIO_COLUMNS = [
    "generated_at",
    "universe",
    "benchmark",
    "run_date",
    "horizon_days",
    "top_n",
    "selected_tickers",
    "selected_count",
    "completed_count",
    "basket_forward_return",
    "basket_benchmark_forward_return",
    "basket_excess_forward_return",
    "cost_bps",
    "basket_forward_return_after_cost",
    "basket_excess_return_after_cost",
    "validation_status",
]

VALIDATION_COMPLETED = "COMPLETED"
VALIDATION_PENDING = "PENDING"
VALIDATION_MISSING_TICKER = "MISSING_TICKER_DATA"
VALIDATION_MISSING_BENCHMARK = "MISSING_BENCHMARK_DATA"
VALIDATION_INSUFFICIENT = "INSUFFICIENT_DATA_AT_ENTRY"

INTERPRETATION_GUARDRAILS = [
    "This is validation evidence, not investment advice.",
    "Completed sample size may be small.",
    "Forward observations do not guarantee future behavior.",
    "Transaction costs are simplified.",
    "PIT/survivorship limitations still apply.",
]

VALIDATION_LIMITATIONS = [
    "Validation reads historical scores and later realized returns; it does not change scoring logic.",
    "Pending horizons remain incomplete until sufficient future market data exists.",
    "Top-N baskets use equal-weight completed observations only.",
    "Transaction cost sensitivity applies a simplified round-trip bps deduction.",
]

FORBIDDEN_LANGUAGE = [
    "buy",
    "sell",
    "recommendation",
    "edge confirmed",
    "profit guaranteed",
    "outperform expected",
    "investment advice",
    "guaranteed",
]


def build_validation_detail(
    *,
    outcomes_df: pd.DataFrame | None,
    score_history_df: pd.DataFrame | None,
    market_data: dict[str, pd.DataFrame] | None,
    benchmark_df: pd.DataFrame | None,
    horizons: tuple[int, ...],
    generated_at: str,
) -> pd.DataFrame:
    detail_rows: list[dict[str, object]] = []
    if outcomes_df is not None and not outcomes_df.empty:
        detail_rows.extend(_detail_rows_from_outcomes(outcomes_df))

    if score_history_df is not None and not score_history_df.empty and market_data is not None and benchmark_df is not None:
        detail_rows.extend(
            _detail_rows_from_score_history(
                score_history_df,
                market_data,
                benchmark_df,
                horizons,
                generated_at,
            )
        )

    if not detail_rows:
        return _empty_detail_frame()

    detail = pd.DataFrame(detail_rows)
    detail = _normalize_detail(detail)
    status_order = {
        VALIDATION_COMPLETED: 0,
        "PARTIAL": 1,
        VALIDATION_MISSING_BENCHMARK: 2,
        VALIDATION_MISSING_TICKER: 3,
        VALIDATION_INSUFFICIENT: 4,
        VALIDATION_PENDING: 5,
    }
    detail["_status_order"] = detail["validation_status"].map(status_order).fillna(99)
    detail = detail.sort_values(["run_date", "ticker", "horizon_days", "_status_order"], kind="mergesort")
    detail = detail.drop_duplicates(subset=["run_date", "universe", "benchmark", "ticker", "horizon_days"], keep="first")
    detail = detail.drop(columns=["_status_order"])
    return detail.sort_values(["run_date", "ticker", "horizon_days"], kind="mergesort").reset_index(drop=True)


def build_validation_summary(
    detail_df: pd.DataFrame,
    generated_at: str,
    top_n_values: tuple[int, ...] = (5, 10, 20),
) -> pd.DataFrame:
    if detail_df is None or detail_df.empty:
        return _empty_summary_frame()

    frame = _normalize_detail(detail_df)
    rows: list[dict[str, object]] = []
    for horizon in sorted(frame["horizon_days"].dropna().unique()):
        horizon_df = frame[frame["horizon_days"] == horizon]
        universe = str(horizon_df["universe"].iloc[0])
        benchmark = str(horizon_df["benchmark"].iloc[0])
        rows.extend(_label_summary_rows(horizon_df, generated_at, universe, benchmark, int(horizon)))
        rows.extend(_score_bucket_summary_rows(horizon_df, generated_at, universe, benchmark, int(horizon)))
        rows.extend(_rank_bucket_summary_rows(horizon_df, generated_at, universe, benchmark, int(horizon)))
        rows.extend(_top_n_summary_rows(horizon_df, generated_at, universe, benchmark, int(horizon), top_n_values))
    if not rows:
        return _empty_summary_frame()
    summary = pd.DataFrame(rows, columns=VALIDATION_SUMMARY_COLUMNS)
    return summary.sort_values(["horizon_days", "group_type", "group_name"], kind="mergesort").reset_index(drop=True)


def build_topn_portfolio_validation(
    detail_df: pd.DataFrame,
    generated_at: str,
    top_n_values: tuple[int, ...],
    cost_bps_values: tuple[int, ...],
) -> pd.DataFrame:
    if detail_df is None or detail_df.empty:
        return _empty_topn_frame()

    frame = _normalize_detail(detail_df)
    rows: list[dict[str, object]] = []
    group_keys = ["universe", "benchmark", "run_date", "horizon_days"]
    for group_key, group in frame.groupby(group_keys, dropna=False, sort=True):
        universe, benchmark, run_date, horizon_days = group_key
        ranked = group.sort_values(["rank", "final_score"], ascending=[True, False], kind="mergesort")
        for top_n in top_n_values:
            selected = ranked.head(int(top_n))
            for cost_bps in cost_bps_values:
                rows.append(
                    _topn_row(
                        selected=selected,
                        generated_at=generated_at,
                        universe=str(universe),
                        benchmark=str(benchmark),
                        run_date=str(run_date),
                        horizon_days=int(horizon_days),
                        top_n=int(top_n),
                        cost_bps=int(cost_bps),
                    )
                )
    if not rows:
        return _empty_topn_frame()
    return pd.DataFrame(rows, columns=TOPN_PORTFOLIO_COLUMNS)


def build_validation_report(
    detail_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    generated_at: str,
    config: ScoreReturnValidationConfig,
) -> dict[str, object]:
    frame = _normalize_detail(detail_df) if detail_df is not None and not detail_df.empty else _empty_detail_frame()
    status = frame["validation_status"].astype(str) if not frame.empty else pd.Series(dtype=str)
    universe = str(frame["universe"].iloc[0]) if not frame.empty else ""
    benchmark = str(frame["benchmark"].iloc[0]) if not frame.empty else ""

    return {
        "generated_at": generated_at,
        "universe": universe,
        "benchmark": benchmark,
        "horizons": list(config.horizons),
        "cost_bps_values": list(config.cost_bps_values),
        "total_observations": int(len(frame)),
        "completed_observations": int((status == VALIDATION_COMPLETED).sum()) if not frame.empty else 0,
        "pending_observations": int((status == VALIDATION_PENDING).sum()) if not frame.empty else 0,
        "topn_results_summary": _topn_report_summary(topn_df),
        "label_results_summary": _summary_subset(summary_df, "label"),
        "score_bucket_results_summary": _summary_subset(summary_df, "score_bucket"),
        "rank_bucket_results_summary": _summary_subset(summary_df, "rank_bucket"),
        "correlation_summary": build_correlation_summary(frame),
        "limitations": list(VALIDATION_LIMITATIONS),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS),
    }


def build_correlation_summary(detail_df: pd.DataFrame) -> list[dict[str, object]]:
    if detail_df is None or detail_df.empty:
        return []

    frame = _normalize_detail(detail_df)
    completed = frame[frame["validation_status"] == VALIDATION_COMPLETED].copy()
    rows: list[dict[str, object]] = []
    for horizon in sorted(completed["horizon_days"].dropna().unique()):
        subset = completed[completed["horizon_days"] == horizon].dropna(subset=["final_score", "forward_return"])
        if subset.empty:
            continue
        row: dict[str, object] = {
            "horizon_days": int(horizon),
            "completed_count": int(len(subset)),
            "pearson_score_forward_return": _safe_corr(subset["final_score"], subset["forward_return"], method="pearson"),
            "spearman_score_forward_return": _safe_corr(subset["final_score"], subset["forward_return"], method="spearman"),
            "pearson_score_excess_return": _safe_corr(
                subset["final_score"],
                subset["excess_forward_return"],
                method="pearson",
            ),
            "spearman_score_excess_return": _safe_corr(
                subset["final_score"],
                subset["excess_forward_return"],
                method="spearman",
            ),
            "pearson_rank_forward_return": _safe_corr(subset["rank"], subset["forward_return"], method="pearson"),
            "spearman_rank_forward_return": _safe_corr(subset["rank"], subset["forward_return"], method="spearman"),
            "sample_note": _sample_note(int(len(subset))),
        }
        rows.append(row)
    return rows


def write_validation_detail(path: Path, detail_df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = _normalize_detail(detail_df) if detail_df is not None else _empty_detail_frame()
    out.to_csv(path, index=False)
    return path


def write_validation_summary(path: Path, summary_df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = summary_df.copy() if summary_df is not None else _empty_summary_frame()
    for column in VALIDATION_SUMMARY_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out[VALIDATION_SUMMARY_COLUMNS].to_csv(path, index=False)
    return path


def write_topn_portfolio_validation(path: Path, topn_df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = topn_df.copy() if topn_df is not None else _empty_topn_frame()
    for column in TOPN_PORTFOLIO_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out[TOPN_PORTFOLIO_COLUMNS].to_csv(path, index=False)
    return path


def write_validation_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report(report), indent=2), encoding="utf-8")
    return path


def _sanitize_report(value: object) -> object:
    if isinstance(value, float):
        if pd.isna(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(key): _sanitize_report(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_report(item) for item in value]
    return value


def update_score_return_validation(
    config: ScoringConfig,
    generated_at: str,
    outcomes_path: Path,
    score_history_path: Path,
    market_data: dict[str, pd.DataFrame] | None,
    benchmark_df: pd.DataFrame | None,
) -> dict[str, Path]:
    validation = config.score_return_validation
    if not validation.enabled:
        return {}

    detail_path = _resolve_path(config.output_dir, validation.output_detail_file)
    summary_path = _resolve_path(config.output_dir, validation.output_summary_file)
    topn_path = _resolve_path(config.output_dir, validation.output_topn_file)
    report_path = _resolve_path(config.output_dir, validation.output_report_file)

    try:
        outcomes_df = pd.read_csv(outcomes_path) if outcomes_path.exists() else pd.DataFrame()
        score_history_df = pd.read_csv(score_history_path) if score_history_path.exists() else pd.DataFrame()
        detail = build_validation_detail(
            outcomes_df=outcomes_df,
            score_history_df=score_history_df,
            market_data=market_data,
            benchmark_df=benchmark_df,
            horizons=validation.horizons,
            generated_at=generated_at,
        )
        summary = build_validation_summary(detail, generated_at, validation.top_n_values)
        topn = build_topn_portfolio_validation(
            detail,
            generated_at,
            validation.top_n_values,
            validation.cost_bps_values,
        )
        report = build_validation_report(detail, summary, topn, generated_at, validation)
        return {
            "score_return_validation_detail": write_validation_detail(detail_path, detail),
            "score_return_validation_summary": write_validation_summary(summary_path, summary),
            "topn_portfolio_validation": write_topn_portfolio_validation(topn_path, topn),
            "score_return_validation_report": write_validation_report(report_path, report),
        }
    except Exception as exc:
        error_report = {
            "generated_at": generated_at,
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "limitations": list(VALIDATION_LIMITATIONS),
            "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS),
        }
        write_validation_report(report_path, error_report)
        write_validation_detail(detail_path, _empty_detail_frame())
        write_validation_summary(summary_path, _empty_summary_frame())
        write_topn_portfolio_validation(topn_path, _empty_topn_frame())
        return {
            "score_return_validation_detail": detail_path,
            "score_return_validation_summary": summary_path,
            "topn_portfolio_validation": topn_path,
            "score_return_validation_report": report_path,
        }


def _detail_rows_from_outcomes(outcomes_df: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _, outcome in outcomes_df.iterrows():
        rows.append(
            {
                "run_date": outcome.get("run_date"),
                "universe": outcome.get("universe"),
                "benchmark": outcome.get("benchmark"),
                "ticker": outcome.get("ticker"),
                "rank": outcome.get("rank_at_run"),
                "final_score": outcome.get("score_at_run"),
                "label": outcome.get("label_at_run"),
                "horizon_days": outcome.get("horizon_days"),
                "entry_date": outcome.get("entry_date"),
                "outcome_date": outcome.get("outcome_date"),
                "entry_close": outcome.get("entry_close"),
                "outcome_close": outcome.get("outcome_close"),
                "benchmark_entry_close": outcome.get("benchmark_entry_close"),
                "benchmark_outcome_close": outcome.get("benchmark_outcome_close"),
                "forward_return": outcome.get("forward_return"),
                "benchmark_forward_return": outcome.get("benchmark_forward_return"),
                "excess_forward_return": outcome.get("excess_forward_return"),
                "validation_status": _map_outcome_status(outcome),
            }
        )
    return rows


def _detail_rows_from_score_history(
    score_history_df: pd.DataFrame,
    market_data: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    horizons: tuple[int, ...],
    generated_at: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _, record in score_history_df.iterrows():
        registry_row = pd.Series(
            {
                "run_date": record.get("run_date"),
                "universe": record.get("universe"),
                "universe_display_name": record.get("universe_display_name"),
                "benchmark": record.get("benchmark"),
                "ticker": record.get("ticker"),
                "label": record.get("label"),
                "rank": record.get("rank"),
                "final_score": record.get("final_score"),
                "model_version": record.get("model_version"),
                "tracking_status": "TRACKING" if str(record.get("label")) != "Insufficient Data" else "INSUFFICIENT_DATA_AT_ENTRY",
            }
        )
        ticker_df = market_data.get(str(record.get("ticker")), pd.DataFrame())
        for horizon in horizons:
            outcome = _build_outcome_row(
                record=registry_row,
                horizon_days=int(horizon),
                ticker_df=ticker_df,
                benchmark_prices=benchmark_df,
                outcome_generated_at=generated_at,
            )
            rows.append(
                {
                    "run_date": outcome.get("run_date"),
                    "universe": outcome.get("universe"),
                    "benchmark": outcome.get("benchmark"),
                    "ticker": outcome.get("ticker"),
                    "rank": outcome.get("rank_at_run"),
                    "final_score": outcome.get("score_at_run"),
                    "label": outcome.get("label_at_run"),
                    "horizon_days": outcome.get("horizon_days"),
                    "entry_date": outcome.get("entry_date"),
                    "outcome_date": outcome.get("outcome_date"),
                    "entry_close": outcome.get("entry_close"),
                    "outcome_close": outcome.get("outcome_close"),
                    "benchmark_entry_close": outcome.get("benchmark_entry_close"),
                    "benchmark_outcome_close": outcome.get("benchmark_outcome_close"),
                    "forward_return": outcome.get("forward_return"),
                    "benchmark_forward_return": outcome.get("benchmark_forward_return"),
                    "excess_forward_return": outcome.get("excess_forward_return"),
                    "validation_status": _map_outcome_status(outcome),
                }
            )
    return rows


def _map_outcome_status(row: pd.Series | dict[str, object]) -> str:
    status = str(row.get("outcome_status") if isinstance(row, dict) else row.get("outcome_status"))
    if status == OUTCOME_INSUFFICIENT:
        return VALIDATION_INSUFFICIENT
    if status == OUTCOME_PENDING:
        return VALIDATION_PENDING
    if status == OUTCOME_MISSING_DATA:
        return VALIDATION_MISSING_TICKER
    if status == OUTCOME_COMPLETED:
        forward_return = row.get("forward_return")
        benchmark_forward_return = row.get("benchmark_forward_return")
        if pd.isna(forward_return):
            return VALIDATION_MISSING_TICKER
        if pd.isna(benchmark_forward_return):
            return VALIDATION_MISSING_BENCHMARK
        return VALIDATION_COMPLETED
    validation_status = row.get("validation_status")
    if validation_status:
        return str(validation_status)
    return status


def _label_summary_rows(
    horizon_df: pd.DataFrame,
    generated_at: str,
    universe: str,
    benchmark: str,
    horizon: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, group in horizon_df.groupby("label", dropna=False, sort=True):
        rows.append(
            _summary_row(
                group,
                generated_at=generated_at,
                universe=universe,
                benchmark=benchmark,
                horizon=horizon,
                group_type="label",
                group_name=str(label),
            )
        )
    return rows


def _score_bucket_summary_rows(
    horizon_df: pd.DataFrame,
    generated_at: str,
    universe: str,
    benchmark: str,
    horizon: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    scored = horizon_df.dropna(subset=["final_score"]).copy()
    if scored.empty:
        return rows

    try:
        scored["score_bucket"] = pd.qcut(
            scored["final_score"],
            q=10,
            duplicates="drop",
            labels=[f"D{index:02d}" for index in range(1, 11)],
        )
        for bucket, group in scored.groupby("score_bucket", dropna=False, sort=True):
            rows.append(
                _summary_row(
                    group,
                    generated_at=generated_at,
                    universe=universe,
                    benchmark=benchmark,
                    horizon=horizon,
                    group_type="score_bucket",
                    group_name=str(bucket),
                )
            )
    except ValueError:
        pass

    percentile = scored["final_score"].rank(pct=True, method="average")
    bucket_map = {
        "top_10pct": percentile >= 0.9,
        "top_20pct": percentile >= 0.8,
        "middle_40pct": (percentile > 0.2) & (percentile < 0.8),
        "bottom_20pct": percentile <= 0.2,
    }
    for bucket_name, mask in bucket_map.items():
        group = scored[mask]
        if group.empty:
            continue
        rows.append(
            _summary_row(
                group,
                generated_at=generated_at,
                universe=universe,
                benchmark=benchmark,
                horizon=horizon,
                group_type="score_bucket",
                group_name=bucket_name,
            )
        )
    return rows


def _rank_bucket_summary_rows(
    horizon_df: pd.DataFrame,
    generated_at: str,
    universe: str,
    benchmark: str,
    horizon: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ranked = horizon_df.dropna(subset=["rank"]).copy()
    if ranked.empty:
        return rows

    try:
        ranked["rank_bucket"] = pd.qcut(
            ranked["rank"],
            q=4,
            duplicates="drop",
            labels=["R1_best", "R2", "R3", "R4_worst"],
        )
        for bucket, group in ranked.groupby("rank_bucket", dropna=False, sort=True):
            rows.append(
                _summary_row(
                    group,
                    generated_at=generated_at,
                    universe=universe,
                    benchmark=benchmark,
                    horizon=horizon,
                    group_type="rank_bucket",
                    group_name=str(bucket),
                )
            )
    except ValueError:
        pass
    return rows


def _top_n_summary_rows(
    horizon_df: pd.DataFrame,
    generated_at: str,
    universe: str,
    benchmark: str,
    horizon: int,
    top_n_values: tuple[int, ...],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run_date, group in horizon_df.groupby("run_date", dropna=False, sort=True):
        ranked = group.sort_values(["rank", "final_score"], ascending=[True, False], kind="mergesort")
        for top_n in top_n_values:
            selected = ranked.head(top_n)
            rows.append(
                _summary_row(
                    selected,
                    generated_at=generated_at,
                    universe=universe,
                    benchmark=benchmark,
                    horizon=horizon,
                    group_type="top_n",
                    group_name=f"top_{top_n}",
                )
            )
    return rows


def _summary_row(
    group: pd.DataFrame,
    *,
    generated_at: str,
    universe: str,
    benchmark: str,
    horizon: int,
    group_type: str,
    group_name: str,
) -> dict[str, object]:
    completed = group[group["validation_status"] == VALIDATION_COMPLETED]
    pending_count = int((group["validation_status"] == VALIDATION_PENDING).sum())
    metrics = _completed_return_metrics(completed.rename(columns={"forward_return": "forward_return"}))
    return {
        "generated_at": generated_at,
        "universe": universe,
        "benchmark": benchmark,
        "horizon_days": horizon,
        "group_type": group_type,
        "group_name": group_name,
        "observation_count": int(len(group)),
        "completed_count": int((group["validation_status"] == VALIDATION_COMPLETED).sum()),
        "pending_count": pending_count,
        "average_forward_return": metrics["average_forward_return"],
        "median_forward_return": metrics["median_forward_return"],
        "average_benchmark_forward_return": metrics["average_benchmark_forward_return"],
        "median_benchmark_forward_return": metrics["median_benchmark_forward_return"],
        "average_excess_forward_return": metrics["average_excess_forward_return"],
        "median_excess_forward_return": metrics["median_excess_forward_return"],
        "positive_forward_rate": metrics["positive_forward_observation_rate"],
        "positive_excess_rate": metrics["positive_excess_observation_rate"],
        "sample_note": _sample_note(int((group["validation_status"] == VALIDATION_COMPLETED).sum())),
    }


def _topn_row(
    *,
    selected: pd.DataFrame,
    generated_at: str,
    universe: str,
    benchmark: str,
    run_date: str,
    horizon_days: int,
    top_n: int,
    cost_bps: int,
) -> dict[str, object]:
    completed = selected[selected["validation_status"] == VALIDATION_COMPLETED]
    basket_forward = completed["forward_return"].dropna()
    basket_benchmark = completed["benchmark_forward_return"].dropna()
    basket_excess = completed["excess_forward_return"].dropna()

    basket_forward_return = float(basket_forward.mean()) if not basket_forward.empty else float("nan")
    basket_benchmark_forward_return = float(basket_benchmark.mean()) if not basket_benchmark.empty else float("nan")
    basket_excess_forward_return = float(basket_excess.mean()) if not basket_excess.empty else float("nan")

    round_trip_cost = 2.0 * float(cost_bps) / 10_000.0
    basket_forward_return_after_cost = (
        basket_forward_return - round_trip_cost if pd.notna(basket_forward_return) else float("nan")
    )
    basket_excess_return_after_cost = (
        basket_excess_forward_return - round_trip_cost if pd.notna(basket_excess_forward_return) else float("nan")
    )

    validation_status = VALIDATION_PENDING
    if len(completed) == len(selected) and len(completed) > 0:
        validation_status = VALIDATION_COMPLETED
    elif len(completed) > 0:
        validation_status = "PARTIAL"

    return {
        "generated_at": generated_at,
        "universe": universe,
        "benchmark": benchmark,
        "run_date": run_date,
        "horizon_days": horizon_days,
        "top_n": top_n,
        "selected_tickers": ",".join(str(ticker) for ticker in selected["ticker"].astype(str)),
        "selected_count": int(len(selected)),
        "completed_count": int(len(completed)),
        "basket_forward_return": basket_forward_return,
        "basket_benchmark_forward_return": basket_benchmark_forward_return,
        "basket_excess_forward_return": basket_excess_forward_return,
        "cost_bps": cost_bps,
        "basket_forward_return_after_cost": basket_forward_return_after_cost,
        "basket_excess_return_after_cost": basket_excess_return_after_cost,
        "validation_status": validation_status,
    }


def _summary_subset(summary_df: pd.DataFrame, group_type: str) -> list[dict[str, object]]:
    if summary_df is None or summary_df.empty:
        return []
    subset = summary_df[summary_df["group_type"] == group_type]
    return subset.to_dict(orient="records")


def _topn_report_summary(topn_df: pd.DataFrame) -> list[dict[str, object]]:
    if topn_df is None or topn_df.empty:
        return []
    grouped = (
        topn_df.groupby(["horizon_days", "top_n", "cost_bps"], dropna=False)
        .agg(
            basket_count=("run_date", "count"),
            average_basket_forward_return=("basket_forward_return", "mean"),
            average_basket_excess_return=("basket_excess_forward_return", "mean"),
            average_basket_forward_return_after_cost=("basket_forward_return_after_cost", "mean"),
            completed_baskets=("validation_status", lambda s: int((s == VALIDATION_COMPLETED).sum())),
        )
        .reset_index()
    )
    return grouped.to_dict(orient="records")


def _safe_corr(left: pd.Series, right: pd.Series, *, method: str) -> float | None:
    aligned = pd.concat([left, right], axis=1).dropna()
    if len(aligned) < 2:
        return None
    if method == "spearman":
        ranked = aligned.rank(method="average")
        value = ranked.iloc[:, 0].corr(ranked.iloc[:, 1], method="pearson")
    else:
        value = aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method=method)
    return None if pd.isna(value) else float(value)


def _normalize_detail(detail_df: pd.DataFrame) -> pd.DataFrame:
    out = detail_df.copy()
    for column in VALIDATION_DETAIL_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[VALIDATION_DETAIL_COLUMNS]
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce").astype("Int64")
    out["final_score"] = pd.to_numeric(out["final_score"], errors="coerce")
    out["horizon_days"] = pd.to_numeric(out["horizon_days"], errors="coerce").astype("Int64")
    for column in [
        "entry_close",
        "outcome_close",
        "benchmark_entry_close",
        "benchmark_outcome_close",
        "forward_return",
        "benchmark_forward_return",
        "excess_forward_return",
    ]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def _empty_detail_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=VALIDATION_DETAIL_COLUMNS)


def _empty_summary_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=VALIDATION_SUMMARY_COLUMNS)


def _empty_topn_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=TOPN_PORTFOLIO_COLUMNS)


def _resolve_path(output_dir: Path, file_name: str | Path) -> Path:
    path = Path(file_name)
    if path.is_absolute():
        return path
    return output_dir / path
