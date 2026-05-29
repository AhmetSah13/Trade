from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import RiskControlledPortfolioValidationConfig, ScoringConfig
from .label_forward_summary import _sample_note
from .ranking_portfolio_simulation import (
    _annualize,
    _drawdown_series,
    _periods_per_year,
    _years_between,
    benchmark_period_return,
    basket_period_return,
    compute_turnover,
    estimate_active_positions,
    parse_ticker_set,
)
from .ranking_robustness import build_benchmark_regime_lookup, load_sector_map
from .score_return_validation import (
    INTERPRETATION_GUARDRAILS,
    VALIDATION_COMPLETED,
    VALIDATION_PENDING,
    _sanitize_report,
)

DEFAULT_RANKING_MODELS = (
    "liquidity_heavy",
    "no_risk_no_pullback",
    "momentum_trend_liquidity_equal",
    "production_final_score",
)

DEFAULT_RISK_CONTROL_RULES = (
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

SELECTION_RULES = frozenset(
    {
        "max_40pct_same_sector",
        "max_60pct_same_sector",
        "keep_existing_if_still_top_10",
        "keep_existing_if_still_top_20",
    }
)

EQUITY_COLUMNS = [
    "generated_at",
    "ranking_model",
    "risk_control_rule",
    "horizon_days",
    "top_n",
    "cost_bps",
    "date",
    "portfolio_value",
    "benchmark_value",
    "exposure_applied",
    "period_return",
    "benchmark_period_return",
    "excess_period_return",
    "drawdown",
    "benchmark_drawdown",
    "active_position_count",
    "turnover_estimate",
]

TRADES_COLUMNS = [
    "generated_at",
    "ranking_model",
    "risk_control_rule",
    "horizon_days",
    "top_n",
    "cost_bps",
    "rebalance_date",
    "ticker",
    "rank_by_model",
    "ranking_score",
    "weight",
    "forward_return",
    "benchmark_forward_return",
    "excess_forward_return",
    "validation_status",
]

SUMMARY_COLUMNS = [
    "generated_at",
    "ranking_model",
    "risk_control_rule",
    "horizon_days",
    "top_n",
    "cost_bps",
    "start_date",
    "end_date",
    "rebalance_count",
    "completed_rebalance_count",
    "total_return",
    "benchmark_total_return",
    "excess_total_return",
    "annualized_return",
    "annualized_excess_return",
    "max_drawdown",
    "benchmark_max_drawdown",
    "volatility",
    "sharpe_like",
    "positive_period_rate",
    "average_turnover",
    "average_exposure",
    "average_active_positions",
    "worst_period_return",
    "best_period_return",
    "return_to_drawdown_ratio",
    "sample_note",
]

VALIDATION_LIMITATIONS = [
    "Risk-controlled portfolio rules are research simulations, not broker execution or production scoring.",
    "Exposure scaling and sector/turnover heuristics approximate risk controls rather than live risk engines.",
    "Sector mapping gaps (unknown sector) reduce concentration-control precision.",
    "Out-of-sample subsamples remain small; relative comparisons are more reliable than absolute return levels.",
]

DO_NOT_CHANGE_YET = [
    "Do not replace production final_score based on risk-controlled simulation alone.",
    "Do not deploy ranking-first selection without separate execution, liquidity, and drawdown governance review.",
    "Do not treat improved return-to-drawdown as proof of live portability.",
]

PRODUCTION_READINESS = {
    "ready_for_scoring_change": False,
    "ready_for_live_execution": False,
    "note": "Risk-controlled validation remains research-only; production scoring and execution are unchanged.",
}


def filter_inputs(
    topn_df: pd.DataFrame,
    config: RiskControlledPortfolioValidationConfig,
) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return pd.DataFrame()
    frame = topn_df.copy()
    if config.ranking_models:
        frame = frame[frame["ranking_model"].isin(list(config.ranking_models))]
    if config.horizons:
        frame = frame[frame["horizon_days"].isin(list(config.horizons))]
    if config.top_n_values:
        frame = frame[frame["top_n"].isin(list(config.top_n_values))]
    if config.cost_bps_values:
        frame = frame[frame["cost_bps"].isin(list(config.cost_bps_values))]
    return frame.reset_index(drop=True)


def compute_regime_exposure(rule: str, regime_row: pd.Series | None) -> float:
    if rule == "no_filter" or rule in SELECTION_RULES:
        return 1.0
    if regime_row is None or regime_row.empty:
        return 1.0

    negative = str(regime_row.get("regime_benchmark_60d_return")) == "benchmark_60d_return_negative"
    high_vol = str(regime_row.get("regime_volatility")) == "high_volatility"

    if rule == "skip_negative_benchmark_60d":
        return 0.0 if negative else 1.0
    if rule == "half_exposure_negative_benchmark_60d":
        return 0.5 if negative else 1.0
    if rule == "half_exposure_high_volatility":
        return 0.5 if high_vol else 1.0
    if rule == "combined_regime_filter":
        if negative and high_vol:
            return 0.0
        if negative or high_vol:
            return 0.5
        return 1.0
    return 1.0


def compute_drawdown_exposure(current_drawdown: float) -> float:
    if current_drawdown < -0.25:
        return 0.25
    if current_drawdown < -0.15:
        return 0.5
    return 1.0


def compute_period_exposure(
    rule: str,
    *,
    regime_row: pd.Series | None,
    current_drawdown: float,
) -> float:
    if rule == "drawdown_de_risking":
        return compute_drawdown_exposure(current_drawdown)
    return compute_regime_exposure(rule, regime_row)


def apply_half_exposure_return(raw_return: float, exposure: float) -> float:
    return float(exposure) * float(raw_return)


def select_tickers_with_sector_cap(
    ranked_tickers: list[str],
    *,
    top_n: int,
    max_sector_share: float,
    sector_map: dict[str, str],
) -> list[str]:
    selected: list[str] = []
    sector_counts: dict[str, int] = {}
    max_per_sector = max(1, int(top_n * max_sector_share))
    for ticker in ranked_tickers:
        if len(selected) >= top_n:
            break
        sector = sector_map.get(ticker.upper(), "unknown")
        if sector_counts.get(sector, 0) >= max_per_sector:
            continue
        selected.append(ticker)
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
    return selected


def select_tickers_turnover_aware(
    ranked_tickers: list[str],
    *,
    previous_tickers: set[str],
    top_n: int,
    keep_threshold: int,
) -> list[str]:
    keep_set = set(ranked_tickers[:keep_threshold])
    kept = [ticker for ticker in sorted(previous_tickers) if ticker in keep_set]
    selected = list(kept)
    for ticker in ranked_tickers:
        if len(selected) >= top_n:
            break
        if ticker not in selected:
            selected.append(ticker)
    return selected[:top_n]


def compute_basket_metrics(
    ticker_rows: pd.DataFrame,
    *,
    cost_bps: int,
) -> tuple[float | None, float | None, str]:
    if ticker_rows.empty:
        return None, None, VALIDATION_PENDING
    completed = ticker_rows[ticker_rows["validation_status"].astype(str) == VALIDATION_COMPLETED]
    forward = pd.to_numeric(completed["forward_return"], errors="coerce").dropna()
    benchmark = pd.to_numeric(completed["benchmark_forward_return"], errors="coerce").dropna()
    if forward.empty or benchmark.empty:
        return None, None, VALIDATION_PENDING
    basket_forward = float(forward.mean())
    basket_benchmark = float(benchmark.mean())
    round_trip = 2.0 * float(cost_bps) / 10_000.0
    if cost_bps > 0:
        basket_forward -= round_trip
    status = VALIDATION_COMPLETED if len(completed) == len(ticker_rows) else "PARTIAL"
    return basket_forward, basket_benchmark, status


def _index_detail(detail_df: pd.DataFrame) -> dict[tuple[str, str, int], pd.DataFrame]:
    if detail_df.empty:
        return {}
    indexed: dict[tuple[str, str, int], pd.DataFrame] = {}
    for key, group in detail_df.groupby(["ranking_model", "run_date", "horizon_days"], sort=False):
        ranking_model, run_date, horizon_days = key
        indexed[(str(ranking_model), str(run_date), int(horizon_days))] = group
    return indexed


def resolve_period_selection(
    *,
    rule: str,
    detail_df: pd.DataFrame,
    detail_index: dict[tuple[str, str, int], pd.DataFrame] | None,
    ranking_model: str,
    run_date: str,
    horizon_days: int,
    top_n: int,
    cost_bps: int,
    topn_row: pd.Series,
    previous_tickers: set[str],
    sector_map: dict[str, str],
) -> tuple[list[str], float | None, float | None, str]:
    if rule not in SELECTION_RULES:
        raw = basket_period_return(topn_row)
        bench = benchmark_period_return(topn_row)
        tickers = sorted(parse_ticker_set(topn_row.get("selected_tickers")))
        status = str(topn_row.get("validation_status", VALIDATION_PENDING))
        return tickers, raw, bench, status

    key = (ranking_model, run_date, int(horizon_days))
    subset = detail_index.get(key) if detail_index is not None else None
    if subset is None:
        subset = detail_df[
            (detail_df["ranking_model"] == ranking_model)
            & (detail_df["run_date"] == run_date)
            & (detail_df["horizon_days"] == horizon_days)
        ].copy()
    if subset.empty:
        return [], None, None, VALIDATION_PENDING
    subset["rank_by_model"] = pd.to_numeric(subset["rank_by_model"], errors="coerce")
    subset = subset.sort_values(["rank_by_model", "ticker"], kind="mergesort")
    ranked = [str(ticker).upper() for ticker in subset["ticker"].tolist()]

    if rule == "max_40pct_same_sector":
        selected = select_tickers_with_sector_cap(
            ranked, top_n=top_n, max_sector_share=0.40, sector_map=sector_map
        )
    elif rule == "max_60pct_same_sector":
        selected = select_tickers_with_sector_cap(
            ranked, top_n=top_n, max_sector_share=0.60, sector_map=sector_map
        )
    elif rule == "keep_existing_if_still_top_10":
        selected = select_tickers_turnover_aware(
            ranked, previous_tickers=previous_tickers, top_n=top_n, keep_threshold=10
        )
    elif rule == "keep_existing_if_still_top_20":
        selected = select_tickers_turnover_aware(
            ranked, previous_tickers=previous_tickers, top_n=top_n, keep_threshold=20
        )
    else:
        selected = ranked[:top_n]

    ticker_rows = subset[subset["ticker"].isin(selected)]
    raw, bench, status = compute_basket_metrics(ticker_rows, cost_bps=cost_bps)
    return selected, raw, bench, status


def build_controlled_equity(
    topn_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    regime_lookup: pd.DataFrame,
    sector_map: dict[str, str],
    generated_at: str,
    risk_rules: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if topn_df is None or topn_df.empty:
        return _empty_equity_frame(), _empty_trades_frame()

    detail = _prepare_detail(detail_df)
    detail_index = _index_detail(detail)
    regime = regime_lookup.copy()
    if not regime.empty:
        regime["run_date"] = regime["run_date"].astype(str)

    equity_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    keys = ["ranking_model", "horizon_days", "top_n", "cost_bps"]
    for key, group in topn_df.groupby(keys, dropna=False, sort=True):
        ranking_model, horizon_days, top_n, cost_bps = key
        subset = group.copy()
        subset["_run_ts"] = pd.to_datetime(subset["run_date"], errors="coerce")
        subset = subset.sort_values("_run_ts", kind="mergesort")

        for rule in risk_rules:
            portfolio_value = 1.0
            benchmark_value = 1.0
            peak_value = 1.0
            previous_tickers: set[str] = set()
            run_dates: list[pd.Timestamp] = []

            for _, topn_row in subset.iterrows():
                run_ts = topn_row["_run_ts"]
                if pd.isna(run_ts):
                    continue
                run_date = str(topn_row["run_date"])
                run_dates.append(run_ts)

                regime_row = None
                if not regime.empty:
                    match = regime[regime["run_date"] == run_date]
                    regime_row = match.iloc[0] if not match.empty else None

                current_drawdown = portfolio_value / peak_value - 1.0 if peak_value > 0 else 0.0
                exposure = compute_period_exposure(
                    rule,
                    regime_row=regime_row,
                    current_drawdown=current_drawdown,
                )

                tickers, raw_return, bench_return, _status = resolve_period_selection(
                    rule=rule,
                    detail_df=detail,
                    detail_index=detail_index,
                    ranking_model=str(ranking_model),
                    run_date=run_date,
                    horizon_days=int(horizon_days),
                    top_n=int(top_n),
                    cost_bps=int(cost_bps),
                    topn_row=topn_row,
                    previous_tickers=previous_tickers,
                    sector_map=sector_map,
                )
                current_tickers = set(tickers)
                turnover = compute_turnover(previous_tickers, current_tickers)
                previous_tickers = current_tickers
                active_count = estimate_active_positions(run_dates, int(horizon_days))
                weight = 1.0 / max(int(top_n), 1)
                detail_key = (str(ranking_model), run_date, int(horizon_days))
                period_detail = detail_index.get(detail_key, pd.DataFrame())
                if not period_detail.empty:
                    for ticker in tickers:
                        match = period_detail[period_detail["ticker"] == ticker]
                        if match.empty:
                            continue
                        row = match.iloc[0]
                        trade_rows.append(
                            {
                                "generated_at": generated_at,
                                "ranking_model": str(ranking_model),
                                "risk_control_rule": rule,
                                "horizon_days": int(horizon_days),
                                "top_n": int(top_n),
                                "cost_bps": int(cost_bps),
                                "rebalance_date": run_date,
                                "ticker": ticker,
                                "rank_by_model": row.get("rank_by_model"),
                                "ranking_score": row.get("ranking_score"),
                                "weight": weight,
                                "forward_return": row.get("forward_return"),
                                "benchmark_forward_return": row.get("benchmark_forward_return"),
                                "excess_forward_return": row.get("excess_forward_return"),
                                "validation_status": row.get("validation_status"),
                            }
                        )

                if raw_return is None or bench_return is None:
                    equity_rows.append(
                        _equity_row(
                            generated_at=generated_at,
                            ranking_model=str(ranking_model),
                            risk_control_rule=rule,
                            horizon_days=int(horizon_days),
                            top_n=int(top_n),
                            cost_bps=int(cost_bps),
                            date=run_ts.date().isoformat(),
                            portfolio_value=portfolio_value,
                            benchmark_value=benchmark_value,
                            exposure_applied=exposure,
                            period_return=pd.NA,
                            benchmark_period_return=pd.NA,
                            active_position_count=active_count,
                            turnover_estimate=turnover,
                        )
                    )
                    continue

                period_return = apply_half_exposure_return(raw_return, exposure)
                portfolio_value *= 1.0 + period_return
                benchmark_value *= 1.0 + bench_return
                peak_value = max(peak_value, portfolio_value)

                equity_rows.append(
                    _equity_row(
                        generated_at=generated_at,
                        ranking_model=str(ranking_model),
                        risk_control_rule=rule,
                        horizon_days=int(horizon_days),
                        top_n=int(top_n),
                        cost_bps=int(cost_bps),
                        date=run_ts.date().isoformat(),
                        portfolio_value=portfolio_value,
                        benchmark_value=benchmark_value,
                        exposure_applied=exposure,
                        period_return=period_return,
                        benchmark_period_return=bench_return,
                        active_position_count=active_count,
                        turnover_estimate=turnover,
                    )
                )

    if not equity_rows:
        return _empty_equity_frame(), _empty_trades_frame()
    equity = pd.DataFrame(equity_rows, columns=EQUITY_COLUMNS)
    equity = _attach_drawdowns(equity).sort_values(
        ["ranking_model", "risk_control_rule", "horizon_days", "top_n", "cost_bps", "date"],
        kind="mergesort",
    ).reset_index(drop=True)
    trades = (
        pd.DataFrame(trade_rows, columns=TRADES_COLUMNS).sort_values(
            ["ranking_model", "risk_control_rule", "horizon_days", "top_n", "cost_bps", "rebalance_date", "ticker"],
            kind="mergesort",
        ).reset_index(drop=True)
        if trade_rows
        else _empty_trades_frame()
    )
    return equity, trades


def build_controlled_trades(
    equity_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    sector_map: dict[str, str],
    generated_at: str,
) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return _empty_trades_frame()

    detail = _prepare_detail(detail_df)
    detail_index = _index_detail(detail)
    rows: list[dict[str, object]] = []
    keys = ["ranking_model", "risk_control_rule", "horizon_days", "top_n", "cost_bps"]
    for key, group in equity_df.groupby(keys, dropna=False, sort=True):
        ranking_model, rule, horizon_days, top_n, cost_bps = key
        topn_subset = topn_df[
            (topn_df["ranking_model"] == ranking_model)
            & (topn_df["horizon_days"] == horizon_days)
            & (topn_df["top_n"] == top_n)
            & (topn_df["cost_bps"] == cost_bps)
        ]
        previous_tickers: set[str] = set()
        for _, eq_row in group.sort_values("date", kind="mergesort").iterrows():
            run_date = str(eq_row["date"])
            topn_match = topn_subset[topn_subset["run_date"] == run_date]
            if topn_match.empty:
                continue
            tickers, _, _, _ = resolve_period_selection(
                rule=str(rule),
                detail_df=detail,
                detail_index=detail_index,
                ranking_model=str(ranking_model),
                run_date=run_date,
                horizon_days=int(horizon_days),
                top_n=int(top_n),
                cost_bps=int(cost_bps),
                topn_row=topn_match.iloc[0],
                previous_tickers=previous_tickers,
                sector_map=sector_map,
            )
            previous_tickers = set(tickers)
            weight = 1.0 / max(int(top_n), 1)
            for ticker in tickers:
                match = detail[
                    (detail["ranking_model"] == ranking_model)
                    & (detail["run_date"] == run_date)
                    & (detail["horizon_days"] == horizon_days)
                    & (detail["ticker"] == ticker)
                ]
                if match.empty:
                    continue
                row = match.iloc[0]
                rows.append(
                    {
                        "generated_at": generated_at,
                        "ranking_model": str(ranking_model),
                        "risk_control_rule": str(rule),
                        "horizon_days": int(horizon_days),
                        "top_n": int(top_n),
                        "cost_bps": int(cost_bps),
                        "rebalance_date": run_date,
                        "ticker": ticker,
                        "rank_by_model": row.get("rank_by_model"),
                        "ranking_score": row.get("ranking_score"),
                        "weight": weight,
                        "forward_return": row.get("forward_return"),
                        "benchmark_forward_return": row.get("benchmark_forward_return"),
                        "excess_forward_return": row.get("excess_forward_return"),
                        "validation_status": row.get("validation_status"),
                    }
                )
    if not rows:
        return _empty_trades_frame()
    return pd.DataFrame(rows, columns=TRADES_COLUMNS)


def build_controlled_summary(
    equity_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if equity_df is None or equity_df.empty:
        return _empty_summary_frame()

    rows: list[dict[str, object]] = []
    keys = ["ranking_model", "risk_control_rule", "horizon_days", "top_n", "cost_bps"]
    for key, group in equity_df.groupby(keys, dropna=False, sort=True):
        ranking_model, rule, horizon_days, top_n, cost_bps = key
        subset = group.sort_values("date", kind="mergesort")
        period_returns = pd.to_numeric(subset["period_return"], errors="coerce").dropna()
        benchmark_returns = pd.to_numeric(subset["benchmark_period_return"], errors="coerce").dropna()
        exposures = pd.to_numeric(subset["exposure_applied"], errors="coerce").dropna()
        turnover = pd.to_numeric(subset["turnover_estimate"], errors="coerce").dropna()
        active_positions = pd.to_numeric(subset["active_position_count"], errors="coerce").dropna()
        drawdown = pd.to_numeric(subset["drawdown"], errors="coerce").dropna()
        benchmark_drawdown = pd.to_numeric(subset["benchmark_drawdown"], errors="coerce").dropna()

        topn_subset = topn_df[
            (topn_df["ranking_model"] == ranking_model)
            & (topn_df["horizon_days"] == horizon_days)
            & (topn_df["top_n"] == top_n)
            & (topn_df["cost_bps"] == cost_bps)
        ]
        rebalance_count = int(len(topn_subset))
        completed_count = int((topn_subset["validation_status"].astype(str) == VALIDATION_COMPLETED).sum())

        start_date = str(subset["date"].iloc[0]) if not subset.empty else pd.NA
        end_date = str(subset["date"].iloc[-1]) if not subset.empty else pd.NA
        total_return = float((1.0 + period_returns).prod() - 1.0) if not period_returns.empty else pd.NA
        benchmark_total_return = (
            float((1.0 + benchmark_returns).prod() - 1.0) if not benchmark_returns.empty else pd.NA
        )
        excess_total_return = (
            float(total_return) - float(benchmark_total_return)
            if pd.notna(total_return) and pd.notna(benchmark_total_return)
            else pd.NA
        )
        years = _years_between(start_date, end_date)
        ann_return = _annualize(float(total_return), years) if pd.notna(total_return) and years else pd.NA
        benchmark_ann = (
            _annualize(float(benchmark_total_return), years)
            if pd.notna(benchmark_total_return) and years
            else pd.NA
        )
        ann_excess = (
            float(ann_return) - float(benchmark_ann)
            if pd.notna(ann_return) and pd.notna(benchmark_ann)
            else pd.NA
        )
        max_dd = float(drawdown.min()) if not drawdown.empty else pd.NA
        rdd = (
            float(total_return) / abs(float(max_dd))
            if pd.notna(total_return) and pd.notna(max_dd) and float(max_dd) < 0
            else pd.NA
        )
        periods_per_year = _periods_per_year(start_date, end_date, len(period_returns))
        volatility = (
            float(period_returns.std(ddof=0) * (periods_per_year**0.5)) if len(period_returns) > 1 else pd.NA
        )
        sharpe_like = (
            float(ann_return) / float(volatility)
            if pd.notna(ann_return) and pd.notna(volatility) and float(volatility) > 0
            else pd.NA
        )

        rows.append(
            {
                "generated_at": generated_at,
                "ranking_model": str(ranking_model),
                "risk_control_rule": str(rule),
                "horizon_days": int(horizon_days),
                "top_n": int(top_n),
                "cost_bps": int(cost_bps),
                "start_date": start_date,
                "end_date": end_date,
                "rebalance_count": rebalance_count,
                "completed_rebalance_count": completed_count,
                "total_return": total_return,
                "benchmark_total_return": benchmark_total_return,
                "excess_total_return": excess_total_return,
                "annualized_return": ann_return,
                "annualized_excess_return": ann_excess,
                "max_drawdown": max_dd,
                "benchmark_max_drawdown": float(benchmark_drawdown.min()) if not benchmark_drawdown.empty else pd.NA,
                "volatility": volatility,
                "sharpe_like": sharpe_like,
                "positive_period_rate": float((period_returns > 0).mean()) if not period_returns.empty else pd.NA,
                "average_turnover": float(turnover.mean()) if not turnover.empty else pd.NA,
                "average_exposure": float(exposures.mean()) if not exposures.empty else pd.NA,
                "average_active_positions": float(active_positions.mean()) if not active_positions.empty else pd.NA,
                "worst_period_return": float(period_returns.min()) if not period_returns.empty else pd.NA,
                "best_period_return": float(period_returns.max()) if not period_returns.empty else pd.NA,
                "return_to_drawdown_ratio": rdd,
                "sample_note": _sample_note(completed_count),
            }
        )
    if not rows:
        return _empty_summary_frame()
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS).sort_values(
        ["ranking_model", "risk_control_rule", "horizon_days", "top_n", "cost_bps"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_validation_report(
    *,
    generated_at: str,
    config: RiskControlledPortfolioValidationConfig,
    summary_df: pd.DataFrame,
    sector_map: dict[str, str],
) -> dict[str, object]:
    models = list(config.ranking_models)
    rules = list(config.risk_control_rules)
    baseline = _baseline_rows(summary_df, models)
    return {
        "generated_at": generated_at,
        "status": "SUCCESS" if not summary_df.empty else "INSUFFICIENT_INPUT",
        "tested_models": models,
        "tested_risk_controls": rules,
        "horizons": list(config.horizons),
        "top_n_values": list(config.top_n_values),
        "cost_bps_values": list(config.cost_bps_values),
        "baseline_comparison": baseline,
        "best_drawdown_reduction": _best_drawdown_reduction(summary_df, models),
        "best_return_preservation": _best_return_preservation(summary_df, models),
        "best_return_to_drawdown": _best_return_to_drawdown(summary_df, models),
        "liquidity_heavy_risk_findings": _model_risk_findings(summary_df, "liquidity_heavy"),
        "no_risk_no_pullback_risk_findings": _model_risk_findings(summary_df, "no_risk_no_pullback"),
        "recommended_candidate_configuration": _recommended_configuration(summary_df, models),
        "production_readiness": dict(PRODUCTION_READINESS),
        "weak_findings": _weak_findings(summary_df, models),
        "promising_findings": _promising_findings(summary_df, models),
        "limitations": list(VALIDATION_LIMITATIONS)
        + ([f"Sector mapping coverage limited; unknown sector share may remain elevated."] if not sector_map else []),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "Risk-controlled portfolio evidence is validation-only and not a deployment approval.",
        ],
        "do_not_change_yet": list(DO_NOT_CHANGE_YET),
    }


def run_risk_controlled_portfolio_validation(
    *,
    topn_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    sector_map: dict[str, str],
    generated_at: str | None,
    config: RiskControlledPortfolioValidationConfig,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    filtered = filter_inputs(topn_df, config)
    if filtered.empty:
        report = build_validation_report(
            generated_at=generated,
            config=config,
            summary_df=_empty_summary_frame(),
            sector_map=sector_map,
        )
        report["status"] = "INSUFFICIENT_INPUT"
        return {
            "risk_controlled_portfolio_equity": _empty_equity_frame(),
            "risk_controlled_portfolio_trades": _empty_trades_frame(),
            "risk_controlled_portfolio_summary": _empty_summary_frame(),
            "risk_controlled_portfolio_report": report,
        }

    regime_lookup = build_benchmark_regime_lookup(benchmark_df)
    equity, trades = build_controlled_equity(
        filtered,
        detail_df,
        regime_lookup,
        sector_map,
        generated,
        config.risk_control_rules,
    )
    summary = build_controlled_summary(equity, filtered, generated)
    report = build_validation_report(
        generated_at=generated,
        config=config,
        summary_df=summary,
        sector_map=sector_map,
    )
    return {
        "risk_controlled_portfolio_equity": equity,
        "risk_controlled_portfolio_trades": trades,
        "risk_controlled_portfolio_summary": summary,
        "risk_controlled_portfolio_report": report,
    }


def update_risk_controlled_portfolio_validation(
    config: ScoringConfig,
    generated_at: str,
) -> dict[str, Path]:
    validation = config.risk_controlled_portfolio_validation
    if not validation.enabled:
        return {}

    output_dir = config.output_dir
    equity_path = output_dir / validation.output_equity_file
    summary_path = output_dir / validation.output_summary_file
    trades_path = output_dir / validation.output_trades_file
    report_path = output_dir / validation.output_report_file
    topn_path = output_dir / validation.ranking_topn_file
    detail_path = output_dir / validation.ranking_detail_file
    benchmark_path = config.benchmark_dir / f"{config.benchmark}.csv"

    try:
        topn_df = pd.read_csv(topn_path) if topn_path.exists() else pd.DataFrame()
        detail_df = pd.read_csv(detail_path) if detail_path.exists() else pd.DataFrame()
        benchmark_df = pd.read_csv(benchmark_path, parse_dates=["Date"]) if benchmark_path.exists() else pd.DataFrame()
        sector_map = load_sector_map(config.ticker_categories_file)
        results = run_risk_controlled_portfolio_validation(
            topn_df=topn_df,
            detail_df=detail_df,
            benchmark_df=benchmark_df,
            sector_map=sector_map,
            generated_at=generated_at,
            config=validation,
        )
        write_controlled_equity(equity_path, results["risk_controlled_portfolio_equity"])
        write_controlled_summary(summary_path, results["risk_controlled_portfolio_summary"])
        write_controlled_trades(trades_path, results["risk_controlled_portfolio_trades"])
        write_controlled_report(report_path, results["risk_controlled_portfolio_report"])
        return {
            "risk_controlled_portfolio_equity": equity_path,
            "risk_controlled_portfolio_summary": summary_path,
            "risk_controlled_portfolio_trades": trades_path,
            "risk_controlled_portfolio_report": report_path,
        }
    except Exception as exc:
        error_report = build_validation_report(
            generated_at=generated_at,
            config=validation,
            summary_df=_empty_summary_frame(),
            sector_map={},
        )
        error_report["status"] = "ERROR"
        error_report["error_type"] = type(exc).__name__
        error_report["error_message"] = str(exc)
        write_controlled_equity(equity_path, _empty_equity_frame())
        write_controlled_summary(summary_path, _empty_summary_frame())
        write_controlled_trades(trades_path, _empty_trades_frame())
        write_controlled_report(report_path, error_report)
        return {
            "risk_controlled_portfolio_equity": equity_path,
            "risk_controlled_portfolio_summary": summary_path,
            "risk_controlled_portfolio_trades": trades_path,
            "risk_controlled_portfolio_report": report_path,
        }


def write_controlled_equity(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_equity_frame()).to_csv(path, index=False)
    return path


def write_controlled_trades(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_trades_frame()).to_csv(path, index=False)
    return path


def write_controlled_summary(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_summary_frame()).to_csv(path, index=False)
    return path


def write_controlled_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report_extended(report), indent=2), encoding="utf-8")
    return path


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


def _equity_row(
    *,
    generated_at: str,
    ranking_model: str,
    risk_control_rule: str,
    horizon_days: int,
    top_n: int,
    cost_bps: int,
    date: str,
    portfolio_value: float,
    benchmark_value: float,
    exposure_applied: float,
    period_return: object,
    benchmark_period_return: object,
    active_position_count: int,
    turnover_estimate: object,
) -> dict[str, object]:
    if pd.notna(period_return) and pd.notna(benchmark_period_return):
        excess_period_return = float(period_return) - float(benchmark_period_return)
    else:
        excess_period_return = pd.NA
    return {
        "generated_at": generated_at,
        "ranking_model": ranking_model,
        "risk_control_rule": risk_control_rule,
        "horizon_days": horizon_days,
        "top_n": top_n,
        "cost_bps": cost_bps,
        "date": date,
        "portfolio_value": portfolio_value,
        "benchmark_value": benchmark_value,
        "exposure_applied": exposure_applied,
        "period_return": period_return,
        "benchmark_period_return": benchmark_period_return,
        "excess_period_return": excess_period_return,
        "drawdown": pd.NA,
        "benchmark_drawdown": pd.NA,
        "active_position_count": active_position_count,
        "turnover_estimate": turnover_estimate,
    }


def _attach_drawdowns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    keys = ["ranking_model", "risk_control_rule", "horizon_days", "top_n", "cost_bps"]
    drawdowns: list[float | None] = []
    benchmark_drawdowns: list[float | None] = []
    for _, group in out.groupby(keys, sort=False):
        portfolio_values = pd.to_numeric(group["portfolio_value"], errors="coerce")
        benchmark_values = pd.to_numeric(group["benchmark_value"], errors="coerce")
        drawdowns.extend(_drawdown_series(portfolio_values).tolist())
        benchmark_drawdowns.extend(_drawdown_series(benchmark_values).tolist())
    out["drawdown"] = drawdowns
    out["benchmark_drawdown"] = benchmark_drawdowns
    return out


def _prepare_detail(detail_df: pd.DataFrame) -> pd.DataFrame:
    if detail_df is None or detail_df.empty:
        return pd.DataFrame()
    frame = detail_df.copy()
    frame["run_date"] = frame["run_date"].astype(str)
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame["horizon_days"] = pd.to_numeric(frame["horizon_days"], errors="coerce").astype("Int64")
    frame["ranking_model"] = frame["ranking_model"].astype(str)
    return frame


def _focus_slice(summary_df: pd.DataFrame, model: str, rule: str | None = None) -> pd.DataFrame:
    subset = summary_df[
        (summary_df["ranking_model"] == model)
        & (summary_df["horizon_days"] == 60)
        & (summary_df["top_n"] == 5)
        & (summary_df["cost_bps"] == 50)
    ]
    if rule is not None:
        subset = subset[subset["risk_control_rule"] == rule]
    return subset


def _baseline_rows(summary_df: pd.DataFrame, models: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    baseline_model = "production_final_score"
    base = _focus_slice(summary_df, baseline_model, "no_filter")
    if not base.empty:
        rows.append(
            {
                "ranking_model": baseline_model,
                "risk_control_rule": "no_filter",
                "total_return": base.iloc[0]["total_return"],
                "excess_total_return": base.iloc[0]["excess_total_return"],
                "max_drawdown": base.iloc[0]["max_drawdown"],
                "return_to_drawdown_ratio": base.iloc[0]["return_to_drawdown_ratio"],
            }
        )
    for model in models:
        if model == baseline_model:
            continue
        row = _focus_slice(summary_df, model, "no_filter")
        if row.empty:
            continue
        rows.append(
            {
                "ranking_model": model,
                "risk_control_rule": "no_filter",
                "total_return": row.iloc[0]["total_return"],
                "excess_total_return": row.iloc[0]["excess_total_return"],
                "max_drawdown": row.iloc[0]["max_drawdown"],
                "return_to_drawdown_ratio": row.iloc[0]["return_to_drawdown_ratio"],
            }
        )
    return rows or [{"note": "Insufficient baseline comparison sample."}]


def _best_drawdown_reduction(summary_df: pd.DataFrame, models: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in models:
        base = _focus_slice(summary_df, model, "no_filter")
        if base.empty:
            continue
        base_dd = float(base.iloc[0]["max_drawdown"])
        candidates = summary_df[
            (summary_df["ranking_model"] == model)
            & (summary_df["horizon_days"] == 60)
            & (summary_df["top_n"] == 5)
            & (summary_df["cost_bps"] == 50)
            & (summary_df["risk_control_rule"] != "no_filter")
        ].copy()
        if candidates.empty:
            continue
        candidates["_dd"] = pd.to_numeric(candidates["max_drawdown"], errors="coerce")
        best = candidates.sort_values("_dd", ascending=False, kind="mergesort").iloc[0]
        rows.append(
            {
                "ranking_model": model,
                "risk_control_rule": best["risk_control_rule"],
                "baseline_max_drawdown": base_dd,
                "controlled_max_drawdown": float(best["max_drawdown"]),
                "drawdown_improvement": float(best["max_drawdown"]) - base_dd,
            }
        )
    return rows or [{"note": "No drawdown reduction candidates identified."}]


def _best_return_preservation(summary_df: pd.DataFrame, models: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in models:
        base = _focus_slice(summary_df, model, "no_filter")
        if base.empty:
            continue
        base_return = float(base.iloc[0]["total_return"])
        candidates = summary_df[
            (summary_df["ranking_model"] == model)
            & (summary_df["horizon_days"] == 60)
            & (summary_df["cost_bps"] == 50)
            & (summary_df["risk_control_rule"] != "no_filter")
        ].copy()
        if candidates.empty:
            continue
        candidates["_ret"] = pd.to_numeric(candidates["total_return"], errors="coerce")
        candidates["_dd"] = pd.to_numeric(candidates["max_drawdown"], errors="coerce")
        improved = candidates[candidates["_dd"] > float(base.iloc[0]["max_drawdown"])]
        if improved.empty:
            continue
        best = improved.sort_values("_ret", ascending=False, kind="mergesort").iloc[0]
        rows.append(
            {
                "ranking_model": model,
                "risk_control_rule": best["risk_control_rule"],
                "top_n": int(best["top_n"]),
                "baseline_total_return": base_return,
                "controlled_total_return": float(best["_ret"]),
                "return_retention_ratio": float(best["_ret"]) / base_return if base_return else pd.NA,
            }
        )
    return rows or [{"note": "No return-preserving risk-control configuration identified."}]


def _best_return_to_drawdown(summary_df: pd.DataFrame, models: list[str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    focus = summary_df[(summary_df["horizon_days"] == 60) & (summary_df["cost_bps"] == 50)].copy()
    focus["_rdd"] = pd.to_numeric(focus["return_to_drawdown_ratio"], errors="coerce")
    focus = focus.dropna(subset=["_rdd"]).sort_values("_rdd", ascending=False, kind="mergesort")
    for _, row in focus.head(5).iterrows():
        rows.append(
            {
                "ranking_model": row["ranking_model"],
                "risk_control_rule": row["risk_control_rule"],
                "top_n": int(row["top_n"]),
                "return_to_drawdown_ratio": float(row["_rdd"]),
                "total_return": row["total_return"],
                "max_drawdown": row["max_drawdown"],
            }
        )
    return rows or [{"note": "No return-to-drawdown leaders identified."}]


def _model_risk_findings(summary_df: pd.DataFrame, model: str) -> list[str]:
    findings: list[str] = []
    base = _focus_slice(summary_df, model, "no_filter")
    if base.empty:
        return [f"Insufficient risk-control sample for {model}."]
    base_dd = float(base.iloc[0]["max_drawdown"])
    base_ret = float(base.iloc[0]["total_return"])
    findings.append(
        f"{model} no_filter 60d Top-5 at 50 bps: total_return={base_ret:.4f}, max_drawdown={base_dd:.4f}."
    )
    best_rdd = summary_df[
        (summary_df["ranking_model"] == model) & (summary_df["horizon_days"] == 60) & (summary_df["cost_bps"] == 50)
    ].copy()
    best_rdd["_rdd"] = pd.to_numeric(best_rdd["return_to_drawdown_ratio"], errors="coerce")
    best_rdd = best_rdd.dropna(subset=["_rdd"]).sort_values("_rdd", ascending=False, kind="mergesort")
    if not best_rdd.empty:
        top = best_rdd.iloc[0]
        findings.append(
            f"{model} best return_to_drawdown: rule={top['risk_control_rule']} top_n={int(top['top_n'])} "
            f"ratio={float(top['_rdd']):.4f}."
        )
    if base_dd <= -0.40:
        findings.append(f"{model} remains high-drawdown under no_filter; not portable yet without stronger controls.")
    return findings


def _recommended_configuration(summary_df: pd.DataFrame, models: list[str]) -> dict[str, object] | None:
    focus = summary_df[
        (summary_df["ranking_model"].isin(models))
        & (summary_df["horizon_days"] == 60)
        & (summary_df["cost_bps"] == 50)
    ].copy()
    if focus.empty:
        return None
    focus["_rdd"] = pd.to_numeric(focus["return_to_drawdown_ratio"], errors="coerce")
    focus["_ret"] = pd.to_numeric(focus["total_return"], errors="coerce")
    focus["_dd"] = pd.to_numeric(focus["max_drawdown"], errors="coerce")
    focus = focus.dropna(subset=["_rdd", "_ret", "_dd"])
    if focus.empty:
        return None
    focus = focus[(focus["_ret"] > 0) & (focus["_dd"] > -0.35)]
    if focus.empty:
        return {"note": "No configuration met minimum return and drawdown guardrails for recommendation."}
    best = focus.sort_values(["_rdd", "_ret"], ascending=False, kind="mergesort").iloc[0]
    return {
        "ranking_model": best["ranking_model"],
        "risk_control_rule": best["risk_control_rule"],
        "horizon_days": int(best["horizon_days"]),
        "top_n": int(best["top_n"]),
        "cost_bps": int(best["cost_bps"]),
        "return_to_drawdown_ratio": float(best["_rdd"]),
        "note": "Candidate for further validation only; not a production scoring or execution approval.",
    }


def _weak_findings(summary_df: pd.DataFrame, models: list[str]) -> list[str]:
    findings: list[str] = []
    for model in models:
        subset = _focus_slice(summary_df, model, None)
        if subset.empty:
            continue
        for _, row in subset.iterrows():
            dd = pd.to_numeric(row["max_drawdown"], errors="coerce")
            ret = pd.to_numeric(row["total_return"], errors="coerce")
            if pd.notna(dd) and float(dd) <= -0.40:
                findings.append(
                    f"{model} with {row['risk_control_rule']} still shows deep drawdown ({float(dd):.4f})."
                )
            if pd.notna(ret) and float(ret) < 0:
                findings.append(
                    f"{model} with {row['risk_control_rule']} turns negative total return after cost."
                )
    return findings or ["No major risk-control weakness flagged across tested configurations."]


def _promising_findings(summary_df: pd.DataFrame, models: list[str]) -> list[str]:
    findings: list[str] = []
    for model in models:
        if model == "production_final_score":
            continue
        base = _focus_slice(summary_df, model, "no_filter")
        if base.empty:
            continue
        controlled = summary_df[
            (summary_df["ranking_model"] == model)
            & (summary_df["horizon_days"] == 60)
            & (summary_df["cost_bps"] == 50)
            & (summary_df["risk_control_rule"] != "no_filter")
        ].copy()
        controlled["_rdd"] = pd.to_numeric(controlled["return_to_drawdown_ratio"], errors="coerce")
        base_rdd = pd.to_numeric(base.iloc[0]["return_to_drawdown_ratio"], errors="coerce")
        if controlled.empty or pd.isna(base_rdd):
            continue
        improved = controlled[controlled["_rdd"] > float(base_rdd)]
        if improved.empty:
            findings.append(f"{model} risk controls did not improve return_to_drawdown versus no_filter.")
            continue
        top = improved.sort_values("_rdd", ascending=False, kind="mergesort").iloc[0]
        findings.append(
            f"{model} {top['risk_control_rule']} top_n={int(top['top_n'])} improves return_to_drawdown "
            f"versus no_filter (candidate for further validation)."
        )
    return findings or ["Risk-control improvements versus no_filter were limited across models."]


def _empty_equity_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=EQUITY_COLUMNS)


def _empty_trades_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=TRADES_COLUMNS)


def _empty_summary_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SUMMARY_COLUMNS)
