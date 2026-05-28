from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.benchmark_metrics import compute_benchmark_relative_metrics
from research_sandbox.data_loader import load_ohlcv_csv
from research_sandbox.portfolio_simulation import _scenario_trades, simulate_portfolio
from research_sandbox.simple_backtest import backtest_signals
from research_sandbox.vol_trend_sensitivity import _benchmark_features, _find_benchmark_path, _join_features


SCENARIOS = ["baseline", "exclude_high_vol", "low_mid_vol_uptrend_only"]
MAX_POSITIONS = [5, 10, 20]
SUPPORTED_IDEAS = [
    "gap_down_reversal",
    "pead_positive_surprise",
    "pead_positive_surprise_reaction",
    "relative_strength_pullback",
    "benchmark_aware_gap_up_continuation",
    "benchmark_relative_strength_pullback",
    "benchmark_relative_momentum_acceleration",
]
BENCHMARK_REQUIRED_IDEAS = {
    "benchmark_aware_gap_up_continuation",
    "benchmark_relative_strength_pullback",
    "benchmark_relative_momentum_acceleration",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "INF" if value > 0 else "-INF"
    return value


def _profit_factor(returns: pd.Series) -> float | None:
    returns = pd.to_numeric(returns, errors="coerce").dropna()
    winners = returns[returns > 0]
    losers = returns[returns < 0]
    gross_profit = float(winners.sum())
    gross_loss = float(abs(losers.sum()))
    if gross_loss > 0:
        return gross_profit / gross_loss
    if gross_profit > 0:
        return float("inf")
    return None


def _load_idea(name: str):
    if name == "gap_down_reversal":
        from research_sandbox.ideas.gap_down_reversal import generate_signals

        return generate_signals
    if name == "relative_strength_pullback":
        from research_sandbox.ideas.relative_strength_pullback import generate_signals

        return generate_signals
    if name == "benchmark_relative_strength_pullback":
        from research_sandbox.ideas.benchmark_relative_strength_pullback import generate_signals

        return generate_signals
    if name == "benchmark_relative_momentum_acceleration":
        from research_sandbox.ideas.benchmark_relative_momentum_acceleration import generate_signals

        return generate_signals
    if name == "benchmark_aware_gap_up_continuation":
        from research_sandbox.ideas.benchmark_aware_gap_up_continuation import generate_signals

        return generate_signals
    if name == "pead_positive_surprise":
        from research_sandbox.ideas.pead_positive_surprise import generate_signals

        return generate_signals
    if name == "pead_positive_surprise_reaction":
        from research_sandbox.ideas.pead_positive_surprise_reaction import generate_signals

        return generate_signals
    raise ValueError(f"Unsupported idea: {name}")


def _load_trades_and_closes(
    data_dir: Path,
    hold_days: int,
    cost_bps: float,
    idea: str = "relative_strength_pullback",
    benchmark_ohlcv: pd.DataFrame | None = None,
    benchmark_name: str | None = None,
    earnings_file: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    generate_signals = _load_idea(idea)
    if idea in BENCHMARK_REQUIRED_IDEAS and (benchmark_ohlcv is None or benchmark_ohlcv.empty):
        raise ValueError(f"{idea} requires benchmark data for MTM simulation")
    trade_frames: list[pd.DataFrame] = []
    close_frames: list[pd.DataFrame] = []
    for path in sorted(p for p in data_dir.glob("*.csv") if p.is_file()):
        ohlcv = load_ohlcv_csv(path)
        if ohlcv.empty:
            continue
        close_frames.append(ohlcv[["ticker", "date", "close"]].copy())
        params: dict[str, Any] = {}
        if benchmark_ohlcv is not None and not benchmark_ohlcv.empty:
            params.update({"benchmark": benchmark_ohlcv, "benchmark_name": benchmark_name})
        if idea in {"pead_positive_surprise", "pead_positive_surprise_reaction"}:
            if earnings_file is None:
                raise ValueError(f"{idea} requires --earnings-file")
            params["earnings_file"] = str(Path(earnings_file))
        signals = generate_signals(ohlcv, params=params)
        trades, _ = backtest_signals(ohlcv, signals, hold_days=hold_days, cost_bps=cost_bps)
        if not trades.empty:
            trade_frames.append(trades)

    trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    closes = pd.concat(close_frames, ignore_index=True) if close_frames else pd.DataFrame()
    if not trades.empty:
        for col in ["signal_date", "entry_date", "exit_date"]:
            trades[col] = pd.to_datetime(trades[col], errors="coerce")
        trades = trades.dropna(subset=["entry_date", "exit_date"]).sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    if not closes.empty:
        closes["date"] = pd.to_datetime(closes["date"], errors="coerce")
        closes = closes.dropna(subset=["date", "close"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    return trades, closes


def _apply_capacity(trades: pd.DataFrame, max_positions: int, scenario: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()

    max_positions = int(max_positions)
    weight = 1.0 / float(max_positions)
    data = trades.sort_values(["entry_date", "ticker"]).reset_index(drop=True).copy()
    open_positions: list[pd.Timestamp] = []
    rows: list[dict[str, Any]] = []

    for entry_date, group in data.groupby("entry_date", sort=True):
        entry_date = pd.Timestamp(entry_date)
        open_positions = [exit_date for exit_date in open_positions if pd.Timestamp(exit_date) >= entry_date]
        ranked = group.copy()
        ranked["_score_sort"] = pd.to_numeric(ranked.get("score", pd.Series(dtype=float)), errors="coerce").fillna(float("-inf"))
        ranked = ranked.sort_values(["_score_sort", "ticker"], ascending=[False, True])
        slots = max_positions - len(open_positions)
        for idx, (_, row) in enumerate(ranked.iterrows()):
            out = row.drop(labels=["_score_sort"], errors="ignore").to_dict()
            out["scenario"] = scenario
            out["max_positions"] = max_positions
            if idx < slots:
                out["status"] = "TAKEN"
                out["position_weight"] = weight
                open_positions.append(pd.Timestamp(row["exit_date"]))
            else:
                out["status"] = "SKIPPED_CAPACITY"
                out["position_weight"] = 0.0
            rows.append(out)
    return pd.DataFrame(rows)


def _close_lookup(closes: pd.DataFrame) -> dict[str, dict[pd.Timestamp, float]]:
    lookup: dict[str, dict[pd.Timestamp, float]] = {}
    if closes.empty:
        return lookup
    for ticker, group in closes.groupby("ticker"):
        lookup[str(ticker)] = {
            pd.Timestamp(row["date"]): float(row["close"])
            for _, row in group.iterrows()
            if pd.notna(row["date"]) and pd.notna(row["close"])
        }
    return lookup


def _calendar(closes: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    if closes.empty:
        return []
    dates = sorted(pd.Timestamp(d) for d in closes["date"].dropna().unique())
    return [d for d in dates if start <= d <= end]


def _daily_mtm(
    capacity_trades: pd.DataFrame,
    closes: pd.DataFrame,
    max_positions: int,
    scenario: str,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    if capacity_trades.empty:
        summary = _empty_summary(scenario, max_positions)
        return summary, pd.DataFrame(), pd.DataFrame()

    all_trades = capacity_trades.copy()
    accepted = all_trades[all_trades["status"] == "TAKEN"].copy()
    skipped = all_trades[all_trades["status"] == "SKIPPED_CAPACITY"].copy()
    if accepted.empty:
        summary = _empty_summary(scenario, max_positions)
        summary["trade_count_skipped_capacity"] = int(len(skipped))
        return summary, pd.DataFrame(), all_trades

    close_map = _close_lookup(closes)
    start = pd.Timestamp(accepted["entry_date"].min())
    end = pd.Timestamp(accepted["exit_date"].max())
    dates = _calendar(closes, start, end)
    if not dates:
        summary = _empty_summary(scenario, max_positions)
        summary["trade_count_skipped_capacity"] = int(len(skipped))
        summary["missing_mark_count"] = int(len(accepted))
        return summary, pd.DataFrame(), all_trades

    cash = 1.0
    open_positions: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    missing_marks = 0
    accepted = accepted.sort_values(["entry_date", "ticker"]).reset_index(drop=True)

    for day in dates:
        day = pd.Timestamp(day)
        todays_entries = accepted[accepted["entry_date"] == day]
        for _, row in todays_entries.iterrows():
            weight = float(row["position_weight"])
            cash -= weight
            open_positions.append(
                {
                    **row.to_dict(),
                    "last_value": weight,
                    "last_mark_date": None,
                }
            )

        marked_values: list[float] = []
        for pos in open_positions:
            ticker = str(pos["ticker"])
            weight = float(pos["position_weight"])
            entry_price = float(pos["entry_price"])
            exit_date = pd.Timestamp(pos["exit_date"])
            if day == exit_date:
                value = weight * (1.0 + float(pos["net_return"]))
            else:
                close = close_map.get(ticker, {}).get(day)
                if close is None or entry_price <= 0:
                    missing_marks += 1
                    value = float(pos["last_value"])
                else:
                    value = weight * (float(close) / entry_price)
                    pos["last_value"] = value
                    pos["last_mark_date"] = day
            marked_values.append(value)

        cash_before_exits = cash
        open_marked_value_before_exits = sum(marked_values)
        equity_before_exits = cash + sum(marked_values)
        open_count_intraday = len(open_positions)
        open_weight_before_exits = sum(float(pos["position_weight"]) for pos in open_positions)
        still_open: list[dict[str, Any]] = []
        for pos, value in zip(open_positions, marked_values):
            if pd.Timestamp(pos["exit_date"]) == day:
                cash += value
            else:
                pos["last_value"] = value
                still_open.append(pos)
        open_positions = still_open
        open_marked_value_after_exits = sum(float(pos["last_value"]) for pos in open_positions)
        open_weight_after_exits = sum(float(pos["position_weight"]) for pos in open_positions)
        equity_after_exits = cash + open_marked_value_after_exits
        equity_rows.append(
            {
                "scenario": scenario,
                "max_positions": int(max_positions),
                "date": day.date().isoformat(),
                "equity": equity_after_exits,
                "equity_before_exits": equity_before_exits,
                "cash_before_exits": cash_before_exits,
                "cash_after_exits": cash,
                "open_marked_value_before_exits": open_marked_value_before_exits,
                "open_marked_value_after_exits": open_marked_value_after_exits,
                "open_positions": open_count_intraday,
                "open_positions_after_exits": len(open_positions),
                "open_position_weight_sum_before_exits": open_weight_before_exits,
                "open_position_weight_sum_after_exits": open_weight_after_exits,
                "missing_marks_cumulative": missing_marks,
            }
        )

    equity = pd.DataFrame(equity_rows)
    equity["daily_return"] = equity["equity"].pct_change().fillna(0.0)
    equity["running_peak"] = equity["equity"].cummax()
    equity["drawdown"] = equity["equity"] / equity["running_peak"] - 1.0
    equity["year"] = pd.to_datetime(equity["date"]).dt.year

    yearly_returns = []
    for year, group in equity.groupby("year"):
        first_equity = float(group.iloc[0]["equity"])
        last_equity = float(group.iloc[-1]["equity"])
        yearly_returns.append({"year": int(year), "return": (last_equity / first_equity - 1.0) if first_equity > 0 else None})
    yearly_df = pd.DataFrame(yearly_returns)

    daily_returns = pd.to_numeric(equity["daily_return"], errors="coerce").dropna()
    vol = float(daily_returns.std(ddof=0) * math.sqrt(252)) if len(daily_returns) > 1 else None
    sharpe = (
        float((daily_returns.mean() / daily_returns.std(ddof=0)) * math.sqrt(252))
        if len(daily_returns) > 1 and daily_returns.std(ddof=0) > 0
        else None
    )
    final_equity = float(equity.iloc[-1]["equity"])
    years = max((pd.Timestamp(equity.iloc[-1]["date"]) - pd.Timestamp(equity.iloc[0]["date"])).days / 365.25, 0.0)
    cagr = float(final_equity ** (1.0 / years) - 1.0) if years > 0 and final_equity > 0 else None
    closed_returns = pd.to_numeric(accepted["net_return"], errors="coerce").dropna()
    summary = {
        "scenario": scenario,
        "max_positions": int(max_positions),
        "equity_method": "daily_mark_to_market_close_with_exit_net_return",
        "total_return": final_equity - 1.0,
        "cagr": cagr,
        "max_drawdown": float(equity["drawdown"].min()),
        "annualized_volatility": vol,
        "sharpe": sharpe,
        "trade_count_taken": int(len(accepted)),
        "trade_count_skipped_capacity": int(len(skipped)),
        "avg_open_positions": float(equity["open_positions"].mean()),
        "max_open_positions": int(equity["open_positions"].max()),
        "profit_factor": _profit_factor(closed_returns),
        "worst_year_return": float(yearly_df["return"].min()) if not yearly_df.empty else None,
        "yearly_returns": yearly_returns,
        "missing_mark_count": int(missing_marks),
        "start_date": pd.Timestamp(equity.iloc[0]["date"]).date().isoformat(),
        "end_date": pd.Timestamp(equity.iloc[-1]["date"]).date().isoformat(),
    }
    return summary, equity, all_trades


def _empty_summary(scenario: str, max_positions: int) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "max_positions": int(max_positions),
        "equity_method": "daily_mark_to_market_close_with_exit_net_return",
        "total_return": 0.0,
        "cagr": None,
        "max_drawdown": 0.0,
        "annualized_volatility": None,
        "sharpe": None,
        "trade_count_taken": 0,
        "trade_count_skipped_capacity": 0,
        "avg_open_positions": 0.0,
        "max_open_positions": 0,
        "profit_factor": None,
        "worst_year_return": None,
        "yearly_returns": [],
        "missing_mark_count": 0,
    }


def _table_md(df: pd.DataFrame, max_rows: int = 80) -> str:
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).copy()

    def _fmt(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    columns = [str(c) for c in view.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]) for c in view.columns) + " |")
    return "\n".join(lines)


def _benchmark_gate_verdict(rows: list[dict[str, Any]]) -> tuple[str, str]:
    baseline10 = next((row for row in rows if row["scenario"] == "baseline" and row["max_positions"] == 10), None)
    if not baseline10:
        return "INCONCLUSIVE", "missing baseline max_positions=10 simulation"
    metrics = baseline10.get("benchmark_relative")
    if not metrics:
        return "INCONCLUSIVE", "benchmark-relative metrics unavailable"
    required = ["excess_CAGR", "portfolio_sharpe", "benchmark_sharpe", "portfolio_max_drawdown", "benchmark_max_drawdown"]
    if any(metrics.get(key) is None for key in required):
        return "INCONCLUSIVE", f"insufficient benchmark alignment for required metrics: {required}"

    excess_cagr = float(metrics["excess_CAGR"])
    portfolio_sharpe = float(metrics["portfolio_sharpe"])
    benchmark_sharpe = float(metrics["benchmark_sharpe"])
    portfolio_dd = float(metrics["portfolio_max_drawdown"])
    benchmark_dd = float(metrics["benchmark_max_drawdown"])
    drawdown_not_materially_worse = portfolio_dd >= benchmark_dd - 0.05
    if excess_cagr > 0 and portfolio_sharpe >= benchmark_sharpe and drawdown_not_materially_worse:
        return (
            "PASS_BENCHMARK_GATE",
            "baseline max_positions=10 has positive excess CAGR, Sharpe >= benchmark, and drawdown is not more than 5pp worse than benchmark",
        )
    return (
        "FAIL_BENCHMARK_GATE",
        "baseline max_positions=10 does not clear excess CAGR, Sharpe, and drawdown checks versus benchmark",
    )


def _verdict(rows: list[dict[str, Any]]) -> tuple[str, str]:
    baseline = [row for row in rows if row["scenario"] == "baseline"]
    baseline10 = next((row for row in baseline if row["max_positions"] == 10), None)
    baseline20 = next((row for row in baseline if row["max_positions"] == 20), None)
    useful = [
        row
        for row in baseline
        if row["total_return"] > 0
        and isinstance(row["profit_factor"], (int, float))
        and row["profit_factor"] > 1.0
    ]
    unacceptable = [row for row in baseline if row["max_drawdown"] < -0.35]
    if baseline10 and baseline10["total_return"] > 0 and baseline10["max_drawdown"] > -0.35:
        verdict = "SURVIVES_MTM_SANDBOX"
    elif useful and baseline20 and baseline20["max_drawdown"] > -0.35:
        verdict = "SURVIVES_ONLY_WITH_BROAD_CAPACITY"
    elif useful:
        verdict = "EDGE_SURVIVES_BUT_DRAWDOWN_UNACCEPTABLE"
    else:
        verdict = "DOES_NOT_SURVIVE_MTM"
    baseline10_brief = (
        f"total_return={baseline10.get('total_return')}; "
        f"cagr={baseline10.get('cagr')}; "
        f"max_drawdown={baseline10.get('max_drawdown')}; "
        f"profit_factor={baseline10.get('profit_factor')}"
        if baseline10
        else "missing"
    )
    baseline20_brief = (
        f"total_return={baseline20.get('total_return')}; "
        f"cagr={baseline20.get('cagr')}; "
        f"max_drawdown={baseline20.get('max_drawdown')}; "
        f"profit_factor={baseline20.get('profit_factor')}"
        if baseline20
        else "missing"
    )
    reason = (
        f"useful_baseline_count={len(useful)}; "
        f"unacceptable_baseline_drawdown_count={len(unacceptable)}; "
        f"baseline10=({baseline10_brief}); baseline20=({baseline20_brief})"
    )
    return verdict, reason


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    rows = pd.DataFrame(summary["simulations"])
    benchmark_rows = []
    for row in summary["simulations"]:
        metrics = row.get("benchmark_relative") or {}
        if row["max_positions"] != 10 or not metrics:
            continue
        benchmark_rows.append(
            {
                "scenario": row["scenario"],
                "max_positions": row["max_positions"],
                "portfolio_CAGR": metrics.get("portfolio_CAGR"),
                "benchmark_CAGR": metrics.get("benchmark_CAGR"),
                "excess_CAGR": metrics.get("excess_CAGR"),
                "portfolio_max_drawdown": metrics.get("portfolio_max_drawdown"),
                "benchmark_max_drawdown": metrics.get("benchmark_max_drawdown"),
                "portfolio_sharpe": metrics.get("portfolio_sharpe"),
                "benchmark_sharpe": metrics.get("benchmark_sharpe"),
                "beta": metrics.get("beta"),
                "correlation": metrics.get("correlation"),
                "dropped_portfolio_dates_without_benchmark": metrics.get("dropped_portfolio_dates_without_benchmark"),
            }
        )
    benchmark_df = pd.DataFrame(benchmark_rows)
    display_cols = [
        "scenario",
        "max_positions",
        "total_return",
        "cagr",
        "max_drawdown",
        "annualized_volatility",
        "sharpe",
        "trade_count_taken",
        "trade_count_skipped_capacity",
        "avg_open_positions",
        "max_open_positions",
        "profit_factor",
        "worst_year_return",
        "missing_mark_count",
        "event_based_max_drawdown",
    ]
    lines = [
        "# Relative Strength Pullback Daily MTM Portfolio Simulation",
        "",
        "- equity_method: daily_mark_to_market_close_with_exit_net_return",
        "- mark source: ticker daily close from sandbox data directory",
        "- missing close handling: carry last valid marked value for accounting and count `missing_mark_count`",
        "- entry allocation: fixed equal weight = 1 / max_positions",
        "- exit value: uses existing trade net_return to include transaction costs",
        f"- verdict: **{summary['verdict']}**",
        f"- benchmark_gate_verdict: **{summary['benchmark_gate_verdict']}**",
        "",
        "## Simulations",
        "",
        _table_md(rows[display_cols]),
        "",
        "## Benchmark Relative Metrics",
        "",
        f"- benchmark: {summary.get('benchmark')}",
        f"- benchmark_path: {summary.get('benchmark_path')}",
        "- alignment: exact date matches only; benchmark closes are not forward-filled",
        "",
        _table_md(benchmark_df),
        "",
        "## Interpretation",
        "",
        summary["verdict_reason"],
        "",
        summary["benchmark_gate_reason"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    data_dir: str | Path,
    output_dir: str | Path = "research_sandbox/results/relative_strength_pullback_portfolio_mtm",
    benchmark: str = "SPY",
    hold_days: int = 5,
    cost_bps: float = 10.0,
    idea: str = "relative_strength_pullback",
    earnings_file: str | Path | None = "data/earnings.csv",
) -> dict[str, Any]:
    if idea not in SUPPORTED_IDEAS:
        raise ValueError(f"Unsupported idea: {idea}. Supported ideas: {SUPPORTED_IDEAS}")
    data_root = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmark_path = _find_benchmark_path(data_root, benchmark)
    benchmark_ohlcv = load_ohlcv_csv(benchmark_path) if benchmark_path is not None else pd.DataFrame()
    if idea in BENCHMARK_REQUIRED_IDEAS and benchmark_ohlcv.empty:
        raise ValueError(f"Benchmark CSV not found or empty for {benchmark}")

    trades, closes = _load_trades_and_closes(
        data_root,
        hold_days=hold_days,
        cost_bps=cost_bps,
        idea=idea,
        benchmark_ohlcv=benchmark_ohlcv if not benchmark_ohlcv.empty else None,
        benchmark_name=benchmark if benchmark_path is not None else None,
        earnings_file=earnings_file,
    )
    if benchmark_path is not None and not trades.empty:
        trades = _join_features(trades, _benchmark_features(benchmark_path))

    summary_rows: list[dict[str, Any]] = []
    equity_frames: list[pd.DataFrame] = []
    trade_frames: list[pd.DataFrame] = []
    for scenario in SCENARIOS:
        scenario_data = _scenario_trades(trades, scenario)
        for max_positions in MAX_POSITIONS:
            capacity_trades = _apply_capacity(scenario_data, max_positions=max_positions, scenario=scenario)
            summary, equity, portfolio_trades = _daily_mtm(
                capacity_trades=capacity_trades,
                closes=closes,
                max_positions=max_positions,
                scenario=scenario,
            )
            event_summary, _, _ = simulate_portfolio(scenario_data, max_positions=max_positions, scenario=scenario)
            summary["event_based_max_drawdown"] = event_summary.get("max_drawdown")
            summary["event_based_total_return"] = event_summary.get("total_return")
            if benchmark_path is not None and not benchmark_ohlcv.empty and not equity.empty:
                benchmark_metrics, active_series = compute_benchmark_relative_metrics(
                    portfolio_equity=equity,
                    benchmark_ohlcv=benchmark_ohlcv,
                    benchmark_name=benchmark,
                )
                summary["benchmark_relative"] = benchmark_metrics
                if not active_series.empty:
                    active_series = active_series.rename(
                        columns={
                            "portfolio_equity_aligned": "benchmark_aligned_portfolio_equity",
                            "benchmark_equity": "benchmark_aligned_benchmark_equity",
                            "portfolio_daily_return": "benchmark_aligned_portfolio_daily_return",
                            "benchmark_daily_return": "benchmark_daily_return",
                        }
                    )
                    equity = equity.merge(
                        active_series[
                            [
                                "date",
                                "benchmark_close",
                                "benchmark_aligned_portfolio_equity",
                                "benchmark_aligned_benchmark_equity",
                                "benchmark_aligned_portfolio_daily_return",
                                "benchmark_daily_return",
                                "active_return",
                            ]
                        ],
                        on="date",
                        how="left",
                    )
            summary_rows.append(summary)
            if not equity.empty:
                equity_frames.append(equity)
            if not portfolio_trades.empty:
                trade_frames.append(portfolio_trades)

    verdict, reason = _verdict(summary_rows)
    benchmark_gate_verdict, benchmark_gate_reason = _benchmark_gate_verdict(summary_rows)
    summary_doc = {
        "idea": idea,
        "data_dir": str(data_root),
        "hold_days": int(hold_days),
        "cost_bps": float(cost_bps),
        "benchmark": benchmark if benchmark_path is not None else None,
        "benchmark_path": str(benchmark_path) if benchmark_path is not None else None,
        "earnings_file": (
            str(Path(earnings_file))
            if idea in {"pead_positive_surprise", "pead_positive_surprise_reaction"} and earnings_file is not None
            else None
        ),
        "assumptions": {
            "equity_method": "daily_mark_to_market_close_with_exit_net_return",
            "entry_allocation": "fixed equal weight = 1 / max_positions",
            "open_mark": "ticker daily close / entry_price",
            "exit_mark": "position_weight * (1 + existing net_return)",
            "missing_close": "carry last valid marked value and increment missing_mark_count",
        },
        "simulations": summary_rows,
        "verdict": verdict,
        "verdict_reason": reason,
        "benchmark_gate_verdict": benchmark_gate_verdict,
        "benchmark_gate_reason": benchmark_gate_reason,
    }

    equity_all = pd.concat(equity_frames, ignore_index=True) if equity_frames else pd.DataFrame()
    trades_all = pd.concat(trade_frames, ignore_index=True, sort=False) if trade_frames else pd.DataFrame()
    equity_all.to_csv(out_dir / "portfolio_mtm_equity.csv", index=False)
    trades_all.to_csv(out_dir / "portfolio_mtm_trades.csv", index=False)
    (out_dir / "portfolio_mtm_summary.json").write_text(
        json.dumps(_json_safe(summary_doc), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_report(out_dir / "portfolio_mtm_report.md", summary_doc)
    return summary_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily mark-to-market sandbox portfolio simulation.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="research_sandbox/results/relative_strength_pullback_portfolio_mtm")
    parser.add_argument("--benchmark", default="SPY", choices=["SPY", "QQQ"])
    parser.add_argument("--hold-days", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--idea", default="relative_strength_pullback", choices=SUPPORTED_IDEAS)
    parser.add_argument("--earnings-file", default="data/earnings.csv")
    args = parser.parse_args()
    summary = run(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        benchmark=args.benchmark,
        hold_days=args.hold_days,
        cost_bps=args.cost_bps,
        idea=args.idea,
        earnings_file=args.earnings_file,
    )
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
