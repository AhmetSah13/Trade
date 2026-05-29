from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import RankingStrategyValidationConfig, ScoringConfig
from .label_forward_summary import _sample_note
from .score_return_validation import (
    INTERPRETATION_GUARDRAILS,
    VALIDATION_COMPLETED,
    VALIDATION_PENDING,
    _sanitize_report,
)

DEFAULT_RANKING_MODELS = (
    "production_final_score",
    "momentum_trend_equal",
    "momentum_trend_liquidity_equal",
    "no_risk_no_pullback",
    "liquidity_heavy",
    "trend_momentum_heavy",
    "inverse_risk_test",
    "no_pullback_test",
)

PRODUCTION_FACTOR_WEIGHTS = {
    "relative_momentum_score": 0.30,
    "trend_quality_score": 0.25,
    "risk_volatility_score": 0.20,
    "liquidity_score": 0.15,
    "pullback_extension_score": 0.10,
}

FACTOR_COLUMNS = [
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
    "final_score",
]

DETAIL_COLUMNS = [
    "generated_at",
    "ranking_model",
    "run_date",
    "universe",
    "benchmark",
    "ticker",
    "horizon_days",
    "rank_by_model",
    "ranking_score",
    "production_final_score",
    "label",
    "forward_return",
    "benchmark_forward_return",
    "excess_forward_return",
    "validation_status",
]

TOPN_COLUMNS = [
    "generated_at",
    "ranking_model",
    "run_date",
    "horizon_days",
    "top_n",
    "cost_bps",
    "selected_tickers",
    "selected_count",
    "completed_count",
    "basket_forward_return",
    "basket_benchmark_forward_return",
    "basket_excess_forward_return",
    "basket_forward_return_after_cost",
    "basket_excess_return_after_cost",
    "validation_status",
]

SUMMARY_COLUMNS = [
    "generated_at",
    "ranking_model",
    "horizon_days",
    "top_n",
    "cost_bps",
    "replay_count",
    "completed_basket_count",
    "average_basket_forward_return",
    "median_basket_forward_return",
    "average_basket_benchmark_return",
    "median_basket_benchmark_return",
    "average_basket_excess_return",
    "median_basket_excess_return",
    "average_basket_excess_return_after_cost",
    "median_basket_excess_return_after_cost",
    "positive_excess_basket_rate",
    "sample_note",
]

VALIDATION_LIMITATIONS = [
    "Ranking strategy validation compares alternative ranking formulas on historical replay data only.",
    "Alternative ranking scores do not change production final_score or label logic.",
    "Top-N baskets use equal-weight completed observations per replay date.",
    "Results remain sample-dependent and are not forward-performance guarantees.",
]

DO_NOT_CHANGE_YET = [
    "Do not replace production final_score until multi-horizon and post-cost robustness are reviewed.",
    "Do not change label thresholds based on ranking validation alone.",
    "Do not treat a single-horizon winner as sufficient evidence for model replacement.",
    "Do not deploy ranking-first selection without separate execution and risk review.",
]

INTERPRETATION_GUARDRAILS_EXTENDED = list(INTERPRETATION_GUARDRAILS) + [
    "Ranking validation compares hypothetical selection rules; it is not live strategy proof.",
]


def compute_ranking_score(model: str, row: pd.Series) -> float | None:
    values = {column: _numeric(row.get(column)) for column in FACTOR_COLUMNS}
    if model == "production_final_score":
        return values["final_score"]

    momentum = values["relative_momentum_score"]
    trend = values["trend_quality_score"]
    risk = values["risk_volatility_score"]
    liquidity = values["liquidity_score"]
    pullback = values["pullback_extension_score"]

    if model == "momentum_trend_equal":
        return _weighted_mean([(momentum, 0.5), (trend, 0.5)])

    if model == "momentum_trend_liquidity_equal":
        return _weighted_mean([(momentum, 1 / 3), (trend, 1 / 3), (liquidity, 1 / 3)])

    if model == "no_risk_no_pullback":
        return _weighted_mean(
            [
                (momentum, 0.30 / 0.70),
                (trend, 0.25 / 0.70),
                (liquidity, 0.15 / 0.70),
            ]
        )

    if model == "no_pullback_test":
        return _weighted_mean(
            [
                (momentum, 0.30 / 0.90),
                (trend, 0.25 / 0.90),
                (risk, 0.20 / 0.90),
                (liquidity, 0.15 / 0.90),
            ]
        )

    if model == "liquidity_heavy":
        return _weighted_mean([(liquidity, 0.50), (trend, 0.25), (momentum, 0.25)])

    if model == "trend_momentum_heavy":
        return _weighted_mean([(trend, 0.40), (momentum, 0.40), (liquidity, 0.20)])

    if model == "inverse_risk_test":
        inverted_risk = None if risk is None else 100.0 - risk
        return _weighted_mean(
            [
                (momentum, PRODUCTION_FACTOR_WEIGHTS["relative_momentum_score"]),
                (trend, PRODUCTION_FACTOR_WEIGHTS["trend_quality_score"]),
                (inverted_risk, PRODUCTION_FACTOR_WEIGHTS["risk_volatility_score"]),
                (liquidity, PRODUCTION_FACTOR_WEIGHTS["liquidity_score"]),
                (pullback, PRODUCTION_FACTOR_WEIGHTS["pullback_extension_score"]),
            ]
        )

    raise ValueError(f"Unknown ranking model: {model}")


def add_ranking_scores(replay_scores_df: pd.DataFrame, model: str) -> pd.DataFrame:
    if replay_scores_df is None or replay_scores_df.empty:
        return pd.DataFrame()

    frame = replay_scores_df.copy()
    if "replay_date" in frame.columns:
        frame["run_date"] = frame["replay_date"].astype(str)
    frame["ranking_model"] = model
    frame["ranking_score"] = frame.apply(lambda row: compute_ranking_score(model, row), axis=1)
    frame["production_final_score"] = pd.to_numeric(frame.get("final_score"), errors="coerce")
    scored = frame.dropna(subset=["ranking_score"]).copy()
    if scored.empty:
        return scored

    scored["rank_by_model"] = (
        scored.groupby("run_date")["ranking_score"]
        .rank(ascending=False, method="first")
        .astype(int)
    )
    return scored


def build_ranking_strategy_detail(
    replay_scores_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    model: str,
    generated_at: str,
    horizons: tuple[int, ...],
) -> pd.DataFrame:
    ranked = add_ranking_scores(replay_scores_df, model)
    if ranked.empty or detail_df is None or detail_df.empty:
        return _empty_detail_frame()

    rank_cols = [
        "run_date",
        "ticker",
        "rank_by_model",
        "ranking_score",
        "production_final_score",
        "label",
    ]
    ranks = ranked[rank_cols].copy()
    ranks["ticker"] = ranks["ticker"].astype(str)

    detail = detail_df.copy()
    detail["run_date"] = detail["run_date"].astype(str)
    detail["ticker"] = detail["ticker"].astype(str)
    detail["horizon_days"] = pd.to_numeric(detail["horizon_days"], errors="coerce").astype("Int64")
    if horizons:
        detail = detail[detail["horizon_days"].isin(list(horizons))]

    merged = detail.drop(columns=["label"], errors="ignore").merge(ranks, on=["run_date", "ticker"], how="inner")
    rows: list[dict[str, object]] = []
    for _, row in merged.iterrows():
        rows.append(
            {
                "generated_at": generated_at,
                "ranking_model": model,
                "run_date": row["run_date"],
                "universe": row.get("universe"),
                "benchmark": row.get("benchmark"),
                "ticker": row["ticker"],
                "horizon_days": int(row["horizon_days"]),
                "rank_by_model": int(row["rank_by_model"]),
                "ranking_score": float(row["ranking_score"]),
                "production_final_score": row.get("production_final_score"),
                "label": row.get("label"),
                "forward_return": row.get("forward_return"),
                "benchmark_forward_return": row.get("benchmark_forward_return"),
                "excess_forward_return": row.get("excess_forward_return"),
                "validation_status": row.get("validation_status"),
            }
        )
    if not rows:
        return _empty_detail_frame()
    out = pd.DataFrame(rows, columns=DETAIL_COLUMNS)
    return out.sort_values(["run_date", "horizon_days", "rank_by_model", "ticker"], kind="mergesort").reset_index(
        drop=True
    )


def build_ranking_strategy_topn(
    detail_df: pd.DataFrame,
    generated_at: str,
    top_n_values: tuple[int, ...],
    cost_bps_values: tuple[int, ...],
) -> pd.DataFrame:
    if detail_df is None or detail_df.empty:
        return _empty_topn_frame()

    rows: list[dict[str, object]] = []
    group_keys = ["ranking_model", "run_date", "horizon_days", "universe", "benchmark"]
    for group_key, group in detail_df.groupby(group_keys, dropna=False, sort=True):
        ranking_model, run_date, horizon_days, universe, benchmark = group_key
        ranked = group.sort_values(["rank_by_model", "ranking_score"], ascending=[True, False], kind="mergesort")
        for top_n in top_n_values:
            selected = ranked.head(int(top_n))
            for cost_bps in cost_bps_values:
                rows.append(
                    _topn_row(
                        selected=selected,
                        generated_at=generated_at,
                        ranking_model=str(ranking_model),
                        run_date=str(run_date),
                        horizon_days=int(horizon_days),
                        universe=str(universe),
                        benchmark=str(benchmark),
                        top_n=int(top_n),
                        cost_bps=int(cost_bps),
                    )
                )
    if not rows:
        return _empty_topn_frame()
    return pd.DataFrame(rows, columns=TOPN_COLUMNS).sort_values(
        ["ranking_model", "horizon_days", "top_n", "cost_bps", "run_date"], kind="mergesort"
    ).reset_index(drop=True)


def build_ranking_strategy_summary(topn_df: pd.DataFrame, generated_at: str) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return _empty_summary_frame()

    rows: list[dict[str, object]] = []
    keys = ["ranking_model", "horizon_days", "top_n", "cost_bps"]
    for key, group in topn_df.groupby(keys, dropna=False, sort=True):
        ranking_model, horizon_days, top_n, cost_bps = key
        completed = group[group["validation_status"] == VALIDATION_COMPLETED]
        excess = pd.to_numeric(completed["basket_excess_forward_return"], errors="coerce").dropna()
        excess_after = pd.to_numeric(completed["basket_excess_return_after_cost"], errors="coerce").dropna()
        forward = pd.to_numeric(completed["basket_forward_return"], errors="coerce").dropna()
        benchmark = pd.to_numeric(completed["basket_benchmark_forward_return"], errors="coerce").dropna()
        rows.append(
            {
                "generated_at": generated_at,
                "ranking_model": ranking_model,
                "horizon_days": int(horizon_days),
                "top_n": int(top_n),
                "cost_bps": int(cost_bps),
                "replay_count": int(group["run_date"].nunique()),
                "completed_basket_count": int(len(completed)),
                "average_basket_forward_return": float(forward.mean()) if not forward.empty else pd.NA,
                "median_basket_forward_return": float(forward.median()) if not forward.empty else pd.NA,
                "average_basket_benchmark_return": float(benchmark.mean()) if not benchmark.empty else pd.NA,
                "median_basket_benchmark_return": float(benchmark.median()) if not benchmark.empty else pd.NA,
                "average_basket_excess_return": float(excess.mean()) if not excess.empty else pd.NA,
                "median_basket_excess_return": float(excess.median()) if not excess.empty else pd.NA,
                "average_basket_excess_return_after_cost": float(excess_after.mean()) if not excess_after.empty else pd.NA,
                "median_basket_excess_return_after_cost": float(excess_after.median()) if not excess_after.empty else pd.NA,
                "positive_excess_basket_rate": float((excess > 0).mean()) if not excess.empty else pd.NA,
                "sample_note": _sample_note(int(len(completed))),
            }
        )
    if not rows:
        return _empty_summary_frame()
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS).sort_values(
        ["ranking_model", "horizon_days", "top_n", "cost_bps"], kind="mergesort"
    ).reset_index(drop=True)


def build_ranking_strategy_report(
    summary_df: pd.DataFrame,
    generated_at: str,
    config: RankingStrategyValidationConfig,
) -> dict[str, object]:
    if summary_df is None or summary_df.empty:
        return _empty_report(generated_at, config, status="INSUFFICIENT_INPUT")

    baseline = "production_final_score"
    best_by_horizon = _best_models_by_horizon(summary_df, cost_bps=0)
    best_after_cost = _best_models_by_horizon(summary_df, cost_bps=50)
    return {
        "generated_at": generated_at,
        "status": "SUCCESS",
        "tested_models": list(config.ranking_models),
        "horizons": list(config.horizons),
        "top_n_values": list(config.top_n_values),
        "cost_bps_values": list(config.cost_bps_values),
        "best_models_by_horizon": best_by_horizon,
        "best_models_after_cost": best_after_cost,
        "production_baseline_comparison": _production_baseline_comparison(summary_df, baseline),
        "robustness_notes": _robustness_notes(summary_df, baseline),
        "weak_findings": _weak_findings(summary_df, baseline),
        "promising_findings": _promising_findings(summary_df, baseline),
        "model_change_candidates": _model_change_candidates(summary_df, baseline),
        "do_not_change_yet": list(DO_NOT_CHANGE_YET),
        "limitations": list(VALIDATION_LIMITATIONS),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS_EXTENDED),
    }


def run_ranking_strategy_validation(
    *,
    replay_scores_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    generated_at: str | None,
    config: RankingStrategyValidationConfig,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    if replay_scores_df is None or replay_scores_df.empty or detail_df is None or detail_df.empty:
        report = _empty_report(generated, config, status="INSUFFICIENT_INPUT")
        return {
            "ranking_strategy_validation_detail": _empty_detail_frame(),
            "ranking_strategy_topn": _empty_topn_frame(),
            "ranking_strategy_validation_summary": _empty_summary_frame(),
            "ranking_strategy_report": report,
        }

    detail_frames: list[pd.DataFrame] = []
    for model in config.ranking_models:
        detail_frames.append(
            build_ranking_strategy_detail(
                replay_scores_df,
                detail_df,
                model,
                generated,
                config.horizons,
            )
        )
    detail = pd.concat(detail_frames, ignore_index=True) if detail_frames else _empty_detail_frame()
    topn = build_ranking_strategy_topn(detail, generated, config.top_n_values, config.cost_bps_values)
    summary = build_ranking_strategy_summary(topn, generated)
    report = build_ranking_strategy_report(summary, generated, config)
    return {
        "ranking_strategy_validation_detail": detail,
        "ranking_strategy_topn": topn,
        "ranking_strategy_validation_summary": summary,
        "ranking_strategy_report": report,
    }


def update_ranking_strategy_validation(config: ScoringConfig, generated_at: str) -> dict[str, Path]:
    validation = config.ranking_strategy_validation
    if not validation.enabled:
        return {}

    output_dir = config.output_dir
    detail_path = output_dir / validation.output_detail_file
    summary_path = output_dir / validation.output_summary_file
    topn_path = output_dir / validation.output_topn_file
    report_path = output_dir / validation.output_report_file

    replay_scores_path = output_dir / validation.replay_scores_file
    detail_input_path = output_dir / validation.detail_file

    try:
        replay_scores = pd.read_csv(replay_scores_path) if replay_scores_path.exists() else pd.DataFrame()
        detail_input = pd.read_csv(detail_input_path) if detail_input_path.exists() else pd.DataFrame()
        results = run_ranking_strategy_validation(
            replay_scores_df=replay_scores,
            detail_df=detail_input,
            generated_at=generated_at,
            config=validation,
        )
        write_ranking_strategy_detail(detail_path, results["ranking_strategy_validation_detail"])
        write_ranking_strategy_topn(topn_path, results["ranking_strategy_topn"])
        write_ranking_strategy_summary(summary_path, results["ranking_strategy_validation_summary"])
        write_ranking_strategy_report(report_path, results["ranking_strategy_report"])
        return {
            "ranking_strategy_validation_detail": detail_path,
            "ranking_strategy_validation_summary": summary_path,
            "ranking_strategy_topn": topn_path,
            "ranking_strategy_report": report_path,
        }
    except Exception as exc:
        error_report = _empty_report(generated_at, validation, status="ERROR")
        error_report["error_type"] = type(exc).__name__
        error_report["error_message"] = str(exc)
        write_ranking_strategy_detail(detail_path, _empty_detail_frame())
        write_ranking_strategy_topn(topn_path, _empty_topn_frame())
        write_ranking_strategy_summary(summary_path, _empty_summary_frame())
        write_ranking_strategy_report(report_path, error_report)
        return {
            "ranking_strategy_validation_detail": detail_path,
            "ranking_strategy_validation_summary": summary_path,
            "ranking_strategy_topn": topn_path,
            "ranking_strategy_report": report_path,
        }


def write_ranking_strategy_detail(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy() if frame is not None else _empty_detail_frame()
    out.to_csv(path, index=False)
    return path


def write_ranking_strategy_topn(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy() if frame is not None else _empty_topn_frame()
    out.to_csv(path, index=False)
    return path


def write_ranking_strategy_summary(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy() if frame is not None else _empty_summary_frame()
    out.to_csv(path, index=False)
    return path


def write_ranking_strategy_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report(report), indent=2), encoding="utf-8")
    return path


def _topn_row(
    *,
    selected: pd.DataFrame,
    generated_at: str,
    ranking_model: str,
    run_date: str,
    horizon_days: int,
    universe: str,
    benchmark: str,
    top_n: int,
    cost_bps: int,
) -> dict[str, object]:
    completed = selected[selected["validation_status"].astype(str) == VALIDATION_COMPLETED]
    basket_forward = pd.to_numeric(completed["forward_return"], errors="coerce").dropna()
    basket_benchmark = pd.to_numeric(completed["benchmark_forward_return"], errors="coerce").dropna()
    basket_excess = pd.to_numeric(completed["excess_forward_return"], errors="coerce").dropna()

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
        "ranking_model": ranking_model,
        "run_date": run_date,
        "horizon_days": horizon_days,
        "top_n": top_n,
        "cost_bps": cost_bps,
        "selected_tickers": ",".join(str(ticker) for ticker in selected["ticker"].astype(str)),
        "selected_count": int(len(selected)),
        "completed_count": int(len(completed)),
        "basket_forward_return": basket_forward_return,
        "basket_benchmark_forward_return": basket_benchmark_forward_return,
        "basket_excess_forward_return": basket_excess_forward_return,
        "basket_forward_return_after_cost": basket_forward_return_after_cost,
        "basket_excess_return_after_cost": basket_excess_return_after_cost,
        "validation_status": validation_status,
    }


def _best_models_by_horizon(summary_df: pd.DataFrame, *, cost_bps: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    subset = summary_df[summary_df["cost_bps"] == cost_bps].copy()
    for horizon in sorted(subset["horizon_days"].dropna().unique()):
        horizon_df = subset[subset["horizon_days"] == horizon].copy()
        if horizon_df.empty:
            continue
        horizon_df["composite_score"] = horizon_df.apply(_composite_model_score, axis=1)
        best = horizon_df.sort_values("composite_score", ascending=False, kind="mergesort").iloc[0]
        rows.append(
            {
                "horizon_days": int(horizon),
                "cost_bps": int(cost_bps),
                "ranking_model": str(best["ranking_model"]),
                "top_n": int(best["top_n"]),
                "average_basket_excess_return": _nullable_float(best["average_basket_excess_return"]),
                "median_basket_excess_return": _nullable_float(best["median_basket_excess_return"]),
                "positive_excess_basket_rate": _nullable_float(best["positive_excess_basket_rate"]),
                "completed_basket_count": int(best["completed_basket_count"]),
                "composite_score": float(best["composite_score"]),
            }
        )
    return rows


def _composite_model_score(row: pd.Series) -> float:
    avg_excess = _nullable_float(row.get("average_basket_excess_return")) or 0.0
    median_excess = _nullable_float(row.get("median_basket_excess_return")) or 0.0
    positive_rate = _nullable_float(row.get("positive_excess_basket_rate")) or 0.0
    after_cost = _nullable_float(row.get("average_basket_excess_return_after_cost")) or 0.0
    sample = float(row.get("completed_basket_count") or 0)
    sample_factor = min(sample / 50.0, 1.0)
    return (avg_excess * 0.35 + median_excess * 0.25 + positive_rate * 0.15 + after_cost * 0.15) * sample_factor


def _production_baseline_comparison(summary_df: pd.DataFrame, baseline: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    zero_cost = summary_df[summary_df["cost_bps"] == 0].copy()
    for horizon in sorted(zero_cost["horizon_days"].dropna().unique()):
        horizon_df = zero_cost[zero_cost["horizon_days"] == horizon]
        baseline_df = horizon_df[horizon_df["ranking_model"] == baseline]
        if baseline_df.empty:
            continue
        for top_n in sorted(horizon_df["top_n"].dropna().unique()):
            slice_df = horizon_df[horizon_df["top_n"] == top_n]
            base_row = slice_df[slice_df["ranking_model"] == baseline]
            if base_row.empty:
                continue
            base_excess = _nullable_float(base_row.iloc[0]["average_basket_excess_return"])
            best_row = slice_df.sort_values("average_basket_excess_return", ascending=False).iloc[0]
            best_excess = _nullable_float(best_row["average_basket_excess_return"])
            rows.append(
                {
                    "horizon_days": int(horizon),
                    "top_n": int(top_n),
                    "baseline_model": baseline,
                    "baseline_average_excess": base_excess,
                    "best_model": str(best_row["ranking_model"]),
                    "best_average_excess": best_excess,
                    "excess_delta_vs_production": (
                        best_excess - base_excess
                        if best_excess is not None and base_excess is not None
                        else None
                    ),
                }
            )
    return rows


def _robustness_notes(summary_df: pd.DataFrame, baseline: str) -> list[str]:
    notes: list[str] = []
    for horizon in sorted(summary_df["horizon_days"].dropna().unique()):
        horizon_df = summary_df[
            (summary_df["horizon_days"] == horizon) & (summary_df["cost_bps"].isin([0, 50]))
        ]
        for model in summary_df["ranking_model"].dropna().unique():
            model_df = horizon_df[horizon_df["ranking_model"] == model]
            zero = model_df[model_df["cost_bps"] == 0]["average_basket_excess_return"]
            high = model_df[model_df["cost_bps"] == 50]["average_basket_excess_return_after_cost"]
            if zero.empty or high.empty:
                continue
            if float(zero.iloc[0]) > 0 and float(high.iloc[0]) > 0:
                notes.append(
                    f"{model} at {int(horizon)}d retains positive average excess after 50 bps round-trip cost."
                )
    if not notes:
        notes.append("No model showed consistent positive excess across all horizons after high cost assumptions.")
    return notes


def _weak_findings(summary_df: pd.DataFrame, baseline: str) -> list[str]:
    findings: list[str] = []
    zero_cost = summary_df[summary_df["cost_bps"] == 0]
    for _, row in zero_cost.iterrows():
        avg_excess = _nullable_float(row["average_basket_excess_return"])
        if avg_excess is not None and avg_excess < 0:
            findings.append(
                f"{row['ranking_model']} Top-{int(row['top_n'])} at {int(row['horizon_days'])}d shows negative average excess return."
            )
    baseline_rows = zero_cost[zero_cost["ranking_model"] == baseline]
    for horizon in sorted(zero_cost["horizon_days"].dropna().unique()):
        alt = zero_cost[
            (zero_cost["horizon_days"] == horizon)
            & (zero_cost["ranking_model"] != baseline)
            & (zero_cost["top_n"] == 10)
        ]
        base = baseline_rows[(baseline_rows["horizon_days"] == horizon) & (baseline_rows["top_n"] == 10)]
        if base.empty or alt.empty:
            continue
        base_excess = _nullable_float(base.iloc[0]["average_basket_excess_return"])
        best_alt = alt.sort_values("average_basket_excess_return", ascending=False).iloc[0]
        best_excess = _nullable_float(best_alt["average_basket_excess_return"])
        if (
            base_excess is not None
            and best_excess is not None
            and (best_excess - base_excess) < 0.001
        ):
            findings.append(
                f"Horizon {int(horizon)}d alternatives do not materially outperform production baseline at Top-10."
            )
    if not findings:
        findings.append("No uniformly weak ranking model dominated the comparison across all slices.")
    return findings


def _promising_findings(summary_df: pd.DataFrame, baseline: str) -> list[str]:
    findings: list[str] = []
    comparisons = _production_baseline_comparison(summary_df, baseline)
    for row in comparisons:
        delta = row.get("excess_delta_vs_production")
        if delta is not None and float(delta) > 0.002:
            findings.append(
                f"Promising validation evidence: {row['best_model']} exceeds production at "
                f"{int(row['horizon_days'])}d Top-{int(row['top_n'])} by {float(delta):.4f} average excess."
            )
    best_60 = summary_df[
        (summary_df["horizon_days"] == 60) & (summary_df["cost_bps"] == 0)
    ].sort_values("average_basket_excess_return", ascending=False)
    if not best_60.empty:
        top = best_60.iloc[0]
        excess = _nullable_float(top["average_basket_excess_return"])
        if excess is not None and excess > 0:
            findings.append(
                f"60d horizon shows the strongest ranking-first basket spread for {top['ranking_model']} Top-{int(top['top_n'])}."
            )
    if not findings:
        findings.append("Alternative ranking models did not show clearly superior validation evidence versus production.")
    return findings


def _model_change_candidates(summary_df: pd.DataFrame, baseline: str) -> list[str]:
    candidates: list[str] = []
    comparisons = _production_baseline_comparison(summary_df, baseline)
    for row in comparisons:
        delta = row.get("excess_delta_vs_production")
        model = row.get("best_model")
        if delta is not None and float(delta) > 0.003 and model != baseline:
            candidates.append(
                f"Model change candidate for follow-up review: {model} at {int(row['horizon_days'])}d Top-{int(row['top_n'])}."
            )

    no_risk = summary_df[
        (summary_df["ranking_model"] == "no_risk_no_pullback") & (summary_df["cost_bps"] == 0)
    ]
    prod = summary_df[
        (summary_df["ranking_model"] == baseline) & (summary_df["cost_bps"] == 0)
    ]
    if not no_risk.empty and not prod.empty:
        for horizon in sorted(no_risk["horizon_days"].dropna().unique()):
            nr = no_risk[no_risk["horizon_days"] == horizon]["average_basket_excess_return"]
            pr = prod[(prod["horizon_days"] == horizon) & (prod["top_n"] == 10)]["average_basket_excess_return"]
            if not nr.empty and not pr.empty:
                if float(nr.max()) > float(pr.iloc[0]) + 0.002:
                    candidates.append(
                        "Removing risk/pullback factors from ranking weights may warrant follow-up analysis."
                    )
                    break

    no_pullback = summary_df[
        (summary_df["ranking_model"] == "no_pullback_test") & (summary_df["cost_bps"] == 0)
    ]
    if not no_pullback.empty and not prod.empty:
        if float(no_pullback["average_basket_excess_return"].max()) > float(prod["average_basket_excess_return"].max()) + 0.002:
            candidates.append("Excluding pullback_extension_score from ranking validation may warrant follow-up analysis.")

    if not candidates:
        candidates.append("No alternative ranking model is a clear model-change candidate versus production baseline.")
    return candidates


def _empty_report(
    generated_at: str,
    config: RankingStrategyValidationConfig,
    *,
    status: str,
) -> dict[str, object]:
    return {
        "generated_at": generated_at,
        "status": status,
        "tested_models": list(config.ranking_models),
        "horizons": list(config.horizons),
        "top_n_values": list(config.top_n_values),
        "cost_bps_values": list(config.cost_bps_values),
        "best_models_by_horizon": [],
        "best_models_after_cost": [],
        "production_baseline_comparison": [],
        "robustness_notes": ["Historical replay inputs were missing or empty."],
        "weak_findings": [],
        "promising_findings": [],
        "model_change_candidates": [],
        "do_not_change_yet": list(DO_NOT_CHANGE_YET),
        "limitations": list(VALIDATION_LIMITATIONS),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS_EXTENDED),
    }


def _empty_detail_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=DETAIL_COLUMNS)


def _empty_topn_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=TOPN_COLUMNS)


def _empty_summary_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SUMMARY_COLUMNS)


def _numeric(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _weighted_mean(parts: list[tuple[float | None, float]]) -> float | None:
    total_weight = 0.0
    total = 0.0
    for value, weight in parts:
        if value is None:
            return None
        total += value * weight
        total_weight += weight
    if total_weight == 0:
        return None
    return total / total_weight


def _nullable_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)
