from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import RankingPortfolioSimulationConfig, ScoringConfig
from .label_forward_summary import _sample_note
from .score_return_validation import (
    INTERPRETATION_GUARDRAILS,
    VALIDATION_COMPLETED,
    VALIDATION_PENDING,
    _sanitize_report,
)

DEFAULT_RANKING_MODELS = (
    "production_final_score",
    "liquidity_heavy",
    "no_risk_no_pullback",
    "momentum_trend_liquidity_equal",
)

EQUITY_COLUMNS = [
    "generated_at",
    "ranking_model",
    "horizon_days",
    "top_n",
    "cost_bps",
    "date",
    "portfolio_value",
    "benchmark_value",
    "excess_value",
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
    "benchmark_annualized_return",
    "annualized_excess_return",
    "max_drawdown",
    "benchmark_max_drawdown",
    "volatility",
    "benchmark_volatility",
    "sharpe_like",
    "positive_period_rate",
    "average_turnover",
    "average_active_positions",
    "worst_period_return",
    "best_period_return",
    "sample_note",
]

SIMULATION_LIMITATIONS = [
    "This is a research-style portfolio simulation from ranking validation outputs, not broker execution.",
    "Returns compound rebalance-period basket outcomes; overlapping holdings are approximated, not fully simulated.",
    "Transaction costs use pre-computed round-trip adjustments from ranking validation when cost_bps > 0.",
    "Out-of-sample subsamples may be small and should be read with extra caution.",
]

PRODUCTION_READINESS = {
    "ready_for_scoring_change": False,
    "ready_for_live_execution": False,
    "note": "Portfolio simulation remains validation-only; production scoring and execution are unchanged.",
}


def filter_topn_frame(topn_df: pd.DataFrame, config: RankingPortfolioSimulationConfig) -> pd.DataFrame:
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


def basket_period_return(row: pd.Series) -> float | None:
    if str(row.get("validation_status")) != VALIDATION_COMPLETED:
        return None
    cost_bps = int(row.get("cost_bps", 0) or 0)
    if cost_bps > 0:
        value = pd.to_numeric(row.get("basket_forward_return_after_cost"), errors="coerce")
    else:
        value = pd.to_numeric(row.get("basket_forward_return"), errors="coerce")
    if pd.isna(value):
        return None
    return float(value)


def benchmark_period_return(row: pd.Series) -> float | None:
    if str(row.get("validation_status")) != VALIDATION_COMPLETED:
        return None
    value = pd.to_numeric(row.get("basket_benchmark_forward_return"), errors="coerce")
    if pd.isna(value):
        return None
    return float(value)


def compute_turnover(previous_tickers: set[str], current_tickers: set[str]) -> float:
    if not current_tickers:
        return pd.NA
    if not previous_tickers:
        return 1.0
    overlap = len(previous_tickers & current_tickers)
    return float(1.0 - overlap / len(current_tickers))


def parse_ticker_set(ticker_blob: object) -> set[str]:
    if ticker_blob is None or pd.isna(ticker_blob):
        return set()
    return {token.strip().upper() for token in str(ticker_blob).split(",") if token.strip()}


def estimate_active_positions(run_dates: list[pd.Timestamp], horizon_days: int) -> int:
    if not run_dates:
        return 0
    current = run_dates[-1]
    window_start = current - pd.Timedelta(days=int(horizon_days * 7 / 5))
    active = sum(1 for date in run_dates if window_start <= date <= current)
    return max(active, 1)


def build_portfolio_equity(topn_df: pd.DataFrame, generated_at: str) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return _empty_equity_frame()

    rows: list[dict[str, object]] = []
    keys = ["ranking_model", "horizon_days", "top_n", "cost_bps"]
    for key, group in topn_df.groupby(keys, dropna=False, sort=True):
        ranking_model, horizon_days, top_n, cost_bps = key
        subset = group.copy()
        subset["_run_ts"] = pd.to_datetime(subset["run_date"], errors="coerce")
        subset = subset.sort_values("_run_ts", kind="mergesort")
        portfolio_value = 1.0
        benchmark_value = 1.0
        previous_tickers: set[str] = set()
        run_dates: list[pd.Timestamp] = []

        for _, row in subset.iterrows():
            run_ts = row["_run_ts"]
            if pd.isna(run_ts):
                continue
            run_dates.append(run_ts)
            period_return = basket_period_return(row)
            benchmark_return = benchmark_period_return(row)
            current_tickers = parse_ticker_set(row.get("selected_tickers"))
            turnover = compute_turnover(previous_tickers, current_tickers)
            previous_tickers = current_tickers
            active_count = estimate_active_positions(run_dates, int(horizon_days))

            if period_return is None or benchmark_return is None:
                rows.append(
                    _equity_row(
                        generated_at=generated_at,
                        ranking_model=str(ranking_model),
                        horizon_days=int(horizon_days),
                        top_n=int(top_n),
                        cost_bps=int(cost_bps),
                        date=run_ts.date().isoformat(),
                        portfolio_value=portfolio_value,
                        benchmark_value=benchmark_value,
                        period_return=pd.NA,
                        benchmark_period_return=pd.NA,
                        active_position_count=active_count,
                        turnover_estimate=turnover,
                    )
                )
                continue

            portfolio_value *= 1.0 + period_return
            benchmark_value *= 1.0 + benchmark_return
            excess_value = portfolio_value - benchmark_value
            rows.append(
                _equity_row(
                    generated_at=generated_at,
                    ranking_model=str(ranking_model),
                    horizon_days=int(horizon_days),
                    top_n=int(top_n),
                    cost_bps=int(cost_bps),
                    date=run_ts.date().isoformat(),
                    portfolio_value=portfolio_value,
                    benchmark_value=benchmark_value,
                    period_return=period_return,
                    benchmark_period_return=benchmark_return,
                    active_position_count=active_count,
                    turnover_estimate=turnover,
                )
            )

    if not rows:
        return _empty_equity_frame()
    frame = pd.DataFrame(rows, columns=EQUITY_COLUMNS)
    frame = _attach_drawdowns(frame)
    return frame.sort_values(
        ["ranking_model", "horizon_days", "top_n", "cost_bps", "date"], kind="mergesort"
    ).reset_index(drop=True)


def build_portfolio_trades(
    detail_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return _empty_trades_frame()

    detail = _prepare_detail(detail_df)
    rows: list[dict[str, object]] = []
    for _, basket in topn_df.iterrows():
        tickers = parse_ticker_set(basket.get("selected_tickers"))
        if not tickers:
            continue
        weight = 1.0 / max(int(basket.get("top_n", len(tickers)) or len(tickers)), 1)
        for ticker in sorted(tickers):
            match = detail[
                (detail["ranking_model"] == str(basket["ranking_model"]))
                & (detail["run_date"] == str(basket["run_date"]))
                & (detail["horizon_days"] == int(basket["horizon_days"]))
                & (detail["ticker"] == ticker)
            ]
            if match.empty:
                rows.append(
                    {
                        "generated_at": generated_at,
                        "ranking_model": str(basket["ranking_model"]),
                        "horizon_days": int(basket["horizon_days"]),
                        "top_n": int(basket["top_n"]),
                        "cost_bps": int(basket["cost_bps"]),
                        "rebalance_date": str(basket["run_date"]),
                        "ticker": ticker,
                        "rank_by_model": pd.NA,
                        "ranking_score": pd.NA,
                        "weight": weight,
                        "forward_return": pd.NA,
                        "benchmark_forward_return": pd.NA,
                        "excess_forward_return": pd.NA,
                        "validation_status": VALIDATION_PENDING,
                    }
                )
                continue
            row = match.iloc[0]
            rows.append(
                {
                    "generated_at": generated_at,
                    "ranking_model": str(basket["ranking_model"]),
                    "horizon_days": int(basket["horizon_days"]),
                    "top_n": int(basket["top_n"]),
                    "cost_bps": int(basket["cost_bps"]),
                    "rebalance_date": str(basket["run_date"]),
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
    return pd.DataFrame(rows, columns=TRADES_COLUMNS).sort_values(
        ["ranking_model", "horizon_days", "top_n", "cost_bps", "rebalance_date", "ticker"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_portfolio_summary(
    equity_df: pd.DataFrame,
    topn_df: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if equity_df is None or equity_df.empty:
        return _empty_summary_frame()

    rows: list[dict[str, object]] = []
    keys = ["ranking_model", "horizon_days", "top_n", "cost_bps"]
    for key, group in equity_df.groupby(keys, dropna=False, sort=True):
        ranking_model, horizon_days, top_n, cost_bps = key
        subset = group.sort_values("date", kind="mergesort")
        period_returns = pd.to_numeric(subset["period_return"], errors="coerce").dropna()
        benchmark_returns = pd.to_numeric(subset["benchmark_period_return"], errors="coerce").dropna()
        topn_subset = topn_df[
            (topn_df["ranking_model"] == ranking_model)
            & (topn_df["horizon_days"] == horizon_days)
            & (topn_df["top_n"] == top_n)
            & (topn_df["cost_bps"] == cost_bps)
        ]
        rebalance_count = int(len(topn_subset))
        completed_count = int((topn_subset["validation_status"].astype(str) == VALIDATION_COMPLETED).sum())
        pending_count = rebalance_count - completed_count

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

        drawdown = pd.to_numeric(subset["drawdown"], errors="coerce").dropna()
        benchmark_drawdown = pd.to_numeric(subset["benchmark_drawdown"], errors="coerce").dropna()
        turnover = pd.to_numeric(subset["turnover_estimate"], errors="coerce").dropna()
        active_positions = pd.to_numeric(subset["active_position_count"], errors="coerce").dropna()

        periods_per_year = _periods_per_year(start_date, end_date, len(period_returns))
        volatility = (
            float(period_returns.std(ddof=0) * (periods_per_year**0.5)) if len(period_returns) > 1 else pd.NA
        )
        benchmark_volatility = (
            float(benchmark_returns.std(ddof=0) * (periods_per_year**0.5))
            if len(benchmark_returns) > 1
            else pd.NA
        )
        sharpe_like = (
            float(ann_return) / float(volatility)
            if pd.notna(ann_return) and pd.notna(volatility) and float(volatility) > 0
            else pd.NA
        )

        sample_note = _sample_note(completed_count)
        if pending_count > 0:
            sample_note = f"{sample_note}; pending_rebalances={pending_count}"

        rows.append(
            {
                "generated_at": generated_at,
                "ranking_model": str(ranking_model),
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
                "benchmark_annualized_return": benchmark_ann,
                "annualized_excess_return": ann_excess,
                "max_drawdown": float(drawdown.min()) if not drawdown.empty else pd.NA,
                "benchmark_max_drawdown": float(benchmark_drawdown.min()) if not benchmark_drawdown.empty else pd.NA,
                "volatility": volatility,
                "benchmark_volatility": benchmark_volatility,
                "sharpe_like": sharpe_like,
                "positive_period_rate": float((period_returns > 0).mean()) if not period_returns.empty else pd.NA,
                "average_turnover": float(turnover.mean()) if not turnover.empty else pd.NA,
                "average_active_positions": float(active_positions.mean()) if not active_positions.empty else pd.NA,
                "worst_period_return": float(period_returns.min()) if not period_returns.empty else pd.NA,
                "best_period_return": float(period_returns.max()) if not period_returns.empty else pd.NA,
                "sample_note": sample_note,
            }
        )
    if not rows:
        return _empty_summary_frame()
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS).sort_values(
        ["ranking_model", "horizon_days", "top_n", "cost_bps"], kind="mergesort"
    ).reset_index(drop=True)


def build_oos_summary_notes(
    equity_df: pd.DataFrame,
    *,
    oos_split_date: str,
) -> list[str]:
    if equity_df is None or equity_df.empty:
        return ["Insufficient out-of-sample portfolio simulation sample."]
    split = pd.Timestamp(oos_split_date)
    notes: list[str] = []
    keys = ["ranking_model", "horizon_days", "top_n", "cost_bps"]
    for key, group in equity_df.groupby(keys, dropna=False, sort=True):
        ranking_model, horizon_days, top_n, cost_bps = key
        if int(horizon_days) != 60 or int(top_n) != 5:
            continue
        subset = group.copy()
        subset["_date_ts"] = pd.to_datetime(subset["date"], errors="coerce")
        oos = subset[subset["_date_ts"] >= split]
        if oos.empty:
            notes.append(f"{ranking_model} has no 2025+ OOS equity periods at 60d Top-5.")
            continue
        period_returns = pd.to_numeric(oos["period_return"], errors="coerce").dropna()
        if period_returns.empty:
            notes.append(f"{ranking_model} OOS periods exist but completed returns are missing.")
            continue
        oos_total = float((1.0 + period_returns).prod() - 1.0)
        notes.append(
            f"{ranking_model} OOS 2025+ compounded return at 60d Top-5 cost {int(cost_bps)} bps: "
            f"{oos_total:.4f} over {len(period_returns)} periods."
        )
        if len(period_returns) < 10:
            notes.append(f"{ranking_model} OOS sample remains small ({len(period_returns)} completed periods).")
    return notes or ["No out-of-sample portfolio notes generated."]


def build_portfolio_report(
    *,
    generated_at: str,
    config: RankingPortfolioSimulationConfig,
    summary_df: pd.DataFrame,
    equity_df: pd.DataFrame,
) -> dict[str, object]:
    models = list(config.ranking_models)
    best_risk = _best_models(summary_df, sort_col="sharpe_like")
    best_return = _best_models(summary_df, sort_col="total_return")
    return {
        "generated_at": generated_at,
        "status": "SUCCESS" if not summary_df.empty else "INSUFFICIENT_INPUT",
        "tested_models": models,
        "horizons": list(config.horizons),
        "top_n_values": list(config.top_n_values),
        "cost_bps_values": list(config.cost_bps_values),
        "cost_note": (
            "When cost_bps > 0, period returns use basket_forward_return_after_cost from ranking validation "
            "(round-trip cost already applied; not double-counted)."
        ),
        "best_models_by_risk_adjusted_view": best_risk,
        "best_models_by_total_return": best_return,
        "drawdown_findings": _drawdown_findings(summary_df, models),
        "turnover_findings": _turnover_findings(summary_df, models),
        "oos_risk_notes": build_oos_summary_notes(equity_df, oos_split_date=config.oos_split_date),
        "benchmark_relative_findings": _benchmark_findings(summary_df, models),
        "weak_findings": _weak_findings(summary_df, models),
        "promising_findings": _promising_findings(summary_df, models),
        "recommended_next_validation": [
            "Extend OOS portfolio sample before any scoring change discussion.",
            "Review turnover and drawdown jointly with ranking robustness outputs.",
            "Validate sector concentration and execution frictions separately.",
        ],
        "production_readiness": dict(PRODUCTION_READINESS),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "Portfolio simulation evidence is research-only and not a deployment approval.",
        ],
        "limitations": list(SIMULATION_LIMITATIONS),
    }


def run_ranking_portfolio_simulation(
    *,
    topn_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    generated_at: str | None,
    config: RankingPortfolioSimulationConfig,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    filtered = filter_topn_frame(topn_df, config)
    if filtered.empty:
        report = build_portfolio_report(
            generated_at=generated,
            config=config,
            summary_df=_empty_summary_frame(),
            equity_df=_empty_equity_frame(),
        )
        report["status"] = "INSUFFICIENT_INPUT"
        return {
            "ranking_portfolio_equity": _empty_equity_frame(),
            "ranking_portfolio_trades": _empty_trades_frame(),
            "ranking_portfolio_summary": _empty_summary_frame(),
            "ranking_portfolio_report": report,
        }

    equity = build_portfolio_equity(filtered, generated)
    trades = build_portfolio_trades(detail_df, filtered, generated)
    summary = build_portfolio_summary(equity, filtered, generated)
    report = build_portfolio_report(
        generated_at=generated,
        config=config,
        summary_df=summary,
        equity_df=equity,
    )
    return {
        "ranking_portfolio_equity": equity,
        "ranking_portfolio_trades": trades,
        "ranking_portfolio_summary": summary,
        "ranking_portfolio_report": report,
    }


def update_ranking_portfolio_simulation(config: ScoringConfig, generated_at: str) -> dict[str, Path]:
    simulation = config.ranking_portfolio_simulation
    if not simulation.enabled:
        return {}

    output_dir = config.output_dir
    equity_path = output_dir / simulation.output_equity_file
    trades_path = output_dir / simulation.output_trades_file
    summary_path = output_dir / simulation.output_summary_file
    report_path = output_dir / simulation.output_report_file
    topn_path = output_dir / simulation.ranking_topn_file
    detail_path = output_dir / simulation.ranking_detail_file

    try:
        topn_df = pd.read_csv(topn_path) if topn_path.exists() else pd.DataFrame()
        detail_df = pd.read_csv(detail_path) if detail_path.exists() else pd.DataFrame()
        results = run_ranking_portfolio_simulation(
            topn_df=topn_df,
            detail_df=detail_df,
            generated_at=generated_at,
            config=simulation,
        )
        write_portfolio_equity(equity_path, results["ranking_portfolio_equity"])
        write_portfolio_trades(trades_path, results["ranking_portfolio_trades"])
        write_portfolio_summary(summary_path, results["ranking_portfolio_summary"])
        write_portfolio_report(report_path, results["ranking_portfolio_report"])
        return {
            "ranking_portfolio_equity": equity_path,
            "ranking_portfolio_trades": trades_path,
            "ranking_portfolio_summary": summary_path,
            "ranking_portfolio_report": report_path,
        }
    except Exception as exc:
        error_report = build_portfolio_report(
            generated_at=generated_at,
            config=simulation,
            summary_df=_empty_summary_frame(),
            equity_df=_empty_equity_frame(),
        )
        error_report["status"] = "ERROR"
        error_report["error_type"] = type(exc).__name__
        error_report["error_message"] = str(exc)
        write_portfolio_equity(equity_path, _empty_equity_frame())
        write_portfolio_trades(trades_path, _empty_trades_frame())
        write_portfolio_summary(summary_path, _empty_summary_frame())
        write_portfolio_report(report_path, error_report)
        return {
            "ranking_portfolio_equity": equity_path,
            "ranking_portfolio_trades": trades_path,
            "ranking_portfolio_summary": summary_path,
            "ranking_portfolio_report": report_path,
        }


def write_portfolio_equity(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_equity_frame()).to_csv(path, index=False)
    return path


def write_portfolio_trades(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_trades_frame()).to_csv(path, index=False)
    return path


def write_portfolio_summary(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_summary_frame()).to_csv(path, index=False)
    return path


def write_portfolio_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report(report), indent=2), encoding="utf-8")
    return path


def _equity_row(
    *,
    generated_at: str,
    ranking_model: str,
    horizon_days: int,
    top_n: int,
    cost_bps: int,
    date: str,
    portfolio_value: float,
    benchmark_value: float,
    period_return: object,
    benchmark_period_return: object,
    active_position_count: int,
    turnover_estimate: object,
) -> dict[str, object]:
    excess_value = portfolio_value - benchmark_value
    if pd.notna(period_return) and pd.notna(benchmark_period_return):
        excess_period_return = float(period_return) - float(benchmark_period_return)
    else:
        excess_period_return = pd.NA
    return {
        "generated_at": generated_at,
        "ranking_model": ranking_model,
        "horizon_days": horizon_days,
        "top_n": top_n,
        "cost_bps": cost_bps,
        "date": date,
        "portfolio_value": portfolio_value,
        "benchmark_value": benchmark_value,
        "excess_value": excess_value,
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
    keys = ["ranking_model", "horizon_days", "top_n", "cost_bps"]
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


def _drawdown_series(values: pd.Series) -> pd.Series:
    peak = values.cummax()
    return values / peak - 1.0


def _prepare_detail(detail_df: pd.DataFrame) -> pd.DataFrame:
    if detail_df is None or detail_df.empty:
        return pd.DataFrame()
    frame = detail_df.copy()
    frame["run_date"] = frame["run_date"].astype(str)
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame["horizon_days"] = pd.to_numeric(frame["horizon_days"], errors="coerce").astype("Int64")
    return frame


def _years_between(start_date: object, end_date: object) -> float | None:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if pd.isna(start) or pd.isna(end) or end <= start:
        return None
    return max((end - start).days / 365.25, 1 / 365.25)


def _annualize(total_return: float, years: float) -> float:
    if years <= 0:
        return total_return
    return (1.0 + total_return) ** (1.0 / years) - 1.0


def _periods_per_year(start_date: object, end_date: object, period_count: int) -> float:
    years = _years_between(start_date, end_date)
    if not years or period_count <= 0:
        return 12.0
    return max(period_count / years, 1.0)


def _best_models(summary_df: pd.DataFrame, *, sort_col: str) -> list[dict[str, object]]:
    if summary_df.empty:
        return []
    focus = summary_df[(summary_df["horizon_days"] == 60) & (summary_df["top_n"] == 5)].copy()
    if focus.empty:
        focus = summary_df.copy()
    focus["_sort"] = pd.to_numeric(focus[sort_col], errors="coerce")
    focus = focus.dropna(subset=["_sort"]).sort_values("_sort", ascending=False, kind="mergesort")
    rows: list[dict[str, object]] = []
    for _, row in focus.head(3).iterrows():
        rows.append(
            {
                "ranking_model": row["ranking_model"],
                "horizon_days": int(row["horizon_days"]),
                "top_n": int(row["top_n"]),
                "cost_bps": int(row["cost_bps"]),
                sort_col: row[sort_col],
            }
        )
    return rows


def _drawdown_findings(summary_df: pd.DataFrame, models: list[str]) -> list[str]:
    if summary_df.empty:
        return ["Insufficient drawdown sample."]
    findings: list[str] = []
    for model in models:
        subset = summary_df[
            (summary_df["ranking_model"] == model) & (summary_df["horizon_days"] == 60) & (summary_df["top_n"] == 5)
        ]
        if subset.empty:
            continue
        worst = subset.sort_values("max_drawdown", kind="mergesort").iloc[0]
        findings.append(
            f"{model} 60d Top-5 max drawdown ranges to {float(worst['max_drawdown']):.4f} at cost {int(worst['cost_bps'])} bps."
        )
    return findings or ["No drawdown findings generated."]


def _turnover_findings(summary_df: pd.DataFrame, models: list[str]) -> list[str]:
    if summary_df.empty:
        return ["Insufficient turnover sample."]
    findings: list[str] = []
    for model in models:
        subset = summary_df[
            (summary_df["ranking_model"] == model) & (summary_df["horizon_days"] == 60) & (summary_df["top_n"] == 5)
        ]
        if subset.empty:
            continue
        avg_turnover = pd.to_numeric(subset["average_turnover"], errors="coerce").mean()
        if pd.notna(avg_turnover):
            findings.append(f"{model} average turnover estimate at 60d Top-5 is {float(avg_turnover):.3f}.")
    return findings or ["No turnover findings generated."]


def _benchmark_findings(summary_df: pd.DataFrame, models: list[str]) -> list[str]:
    if summary_df.empty:
        return ["Insufficient benchmark-relative sample."]
    baseline = "production_final_score"
    findings: list[str] = []
    focus_cost = 50
    for model in models:
        row = summary_df[
            (summary_df["ranking_model"] == model)
            & (summary_df["horizon_days"] == 60)
            & (summary_df["top_n"] == 5)
            & (summary_df["cost_bps"] == focus_cost)
        ]
        base = summary_df[
            (summary_df["ranking_model"] == baseline)
            & (summary_df["horizon_days"] == 60)
            & (summary_df["top_n"] == 5)
            & (summary_df["cost_bps"] == focus_cost)
        ]
        if row.empty or base.empty:
            continue
        excess = pd.to_numeric(row.iloc[0]["excess_total_return"], errors="coerce")
        base_excess = pd.to_numeric(base.iloc[0]["excess_total_return"], errors="coerce")
        if pd.notna(excess) and pd.notna(base_excess):
            if model == baseline:
                continue
            if excess > base_excess:
                findings.append(
                    f"{model} total excess return exceeds production baseline at 60d Top-5 with {focus_cost} bps cost."
                )
            else:
                findings.append(
                    f"{model} total excess return trails production baseline at 60d Top-5 with {focus_cost} bps cost."
                )
    return findings or ["Benchmark-relative portfolio evidence is mixed across models."]


def _weak_findings(summary_df: pd.DataFrame, models: list[str]) -> list[str]:
    findings: list[str] = []
    if summary_df.empty:
        return ["Insufficient portfolio simulation sample."]
    for model in models:
        subset = summary_df[
            (summary_df["ranking_model"] == model) & (summary_df["horizon_days"] == 60) & (summary_df["top_n"] == 5)
        ]
        if subset.empty:
            continue
        worst = pd.to_numeric(subset["max_drawdown"], errors="coerce").min()
        total = pd.to_numeric(subset[subset["cost_bps"] == 50]["total_return"], errors="coerce")
        if pd.notna(worst) and float(worst) <= -0.25:
            findings.append(f"{model} shows deep drawdown ({float(worst):.4f}) in portfolio simulation.")
        if not total.empty and float(total.iloc[0]) < 0:
            findings.append(f"{model} total return turns negative after 50 bps cost at 60d Top-5.")
    return findings or ["No major portfolio weakness flagged across priority models."]


def _promising_findings(summary_df: pd.DataFrame, models: list[str]) -> list[str]:
    findings: list[str] = []
    if summary_df.empty:
        return ["Insufficient portfolio simulation sample."]
    for model in models:
        row = summary_df[
            (summary_df["ranking_model"] == model)
            & (summary_df["horizon_days"] == 60)
            & (summary_df["top_n"] == 5)
            & (summary_df["cost_bps"] == 50)
        ]
        if row.empty:
            continue
        total = pd.to_numeric(row.iloc[0]["total_return"], errors="coerce")
        sharpe = pd.to_numeric(row.iloc[0]["sharpe_like"], errors="coerce")
        if pd.notna(total) and float(total) > 0 and pd.notna(sharpe) and float(sharpe) > 0:
            findings.append(
                f"{model} shows positive total return and sharpe_like at 60d Top-5 with 50 bps cost (candidate for further validation)."
            )
    return findings or ["No clearly promising portfolio simulation pattern identified."]


def _empty_equity_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=EQUITY_COLUMNS)


def _empty_trades_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=TRADES_COLUMNS)


def _empty_summary_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SUMMARY_COLUMNS)
