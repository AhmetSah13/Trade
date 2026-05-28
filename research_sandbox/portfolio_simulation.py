from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.data_loader import load_ohlcv_csv
from research_sandbox.ideas.relative_strength_pullback import generate_signals
from research_sandbox.simple_backtest import backtest_signals
from research_sandbox.vol_trend_sensitivity import _benchmark_features, _find_benchmark_path, _join_features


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


def _build_trades(data_dir: Path, hold_days: int, cost_bps: float) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(p for p in data_dir.glob("*.csv") if p.is_file()):
        ohlcv = load_ohlcv_csv(path)
        if ohlcv.empty:
            continue
        signals = generate_signals(ohlcv, params=None)
        trades, _ = backtest_signals(ohlcv, signals, hold_days=hold_days, cost_bps=cost_bps)
        if not trades.empty:
            frames.append(trades)
    if not frames:
        return pd.DataFrame()
    trades = pd.concat(frames, ignore_index=True)
    for col in ["signal_date", "entry_date", "exit_date"]:
        trades[col] = pd.to_datetime(trades[col], errors="coerce")
    return trades.dropna(subset=["entry_date", "exit_date"]).sort_values(["entry_date", "ticker"]).reset_index(drop=True)


def _scenario_trades(trades: pd.DataFrame, scenario: str) -> pd.DataFrame:
    if scenario == "baseline":
        return trades.copy()
    if scenario == "exclude_high_vol":
        return trades[trades["vol_regime"] != "high_vol"].copy()
    if scenario == "low_mid_vol_uptrend_only":
        return trades[
            trades["vol_regime"].isin(["low_vol", "mid_vol"])
            & trades["trend_regime"].isin(["weak_uptrend", "strong_uptrend"])
        ].copy()
    raise ValueError(f"Unknown scenario: {scenario}")


def _close_positions(open_positions: list[dict[str, Any]], close_date: pd.Timestamp, current_equity: float) -> tuple[list[dict[str, Any]], float, list[dict[str, Any]]]:
    remaining: list[dict[str, Any]] = []
    closed: list[dict[str, Any]] = []
    pnl_sum = 0.0
    for pos in open_positions:
        if pd.Timestamp(pos["exit_date"]) == close_date:
            pnl = float(pos["allocation"]) * float(pos["net_return"])
            pos["portfolio_pnl"] = pnl
            pos["portfolio_return_contribution"] = pnl
            closed.append(pos)
            pnl_sum += pnl
        else:
            remaining.append(pos)
    return remaining, current_equity + pnl_sum, closed


def simulate_portfolio(trades: pd.DataFrame, max_positions: int, scenario: str) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    if trades.empty:
        summary = {
            "scenario": scenario,
            "max_positions": int(max_positions),
            "equity_method": "event_based_realized_on_exit_close",
            "total_return": 0.0,
            "cagr": None,
            "max_drawdown": 0.0,
            "trade_count_taken": 0,
            "trade_count_skipped_capacity": 0,
            "win_rate": None,
            "profit_factor": None,
            "avg_return_per_trade": None,
            "average_open_positions": 0.0,
            "average_exposure": 0.0,
        }
        return summary, pd.DataFrame(), pd.DataFrame()

    max_positions = int(max_positions)
    weight = 1.0 / float(max_positions)
    data = trades.copy().sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    event_dates = sorted(set(data["entry_date"].dropna().tolist()) | set(data["exit_date"].dropna().tolist()))
    current_equity = 1.0
    open_positions: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    equity_rows = []

    first_date = pd.Timestamp(min(event_dates))
    equity_rows.append(
        {
            "scenario": scenario,
            "max_positions": max_positions,
            "date": first_date.date().isoformat(),
            "equity": current_equity,
            "open_positions": 0,
            "event": "initial",
        }
    )

    for event_date in event_dates:
        event_date = pd.Timestamp(event_date)

        # Positions that exited before today's open are already stale if no prior event caught them.
        stale_dates = sorted({pd.Timestamp(pos["exit_date"]) for pos in open_positions if pd.Timestamp(pos["exit_date"]) < event_date})
        for stale_date in stale_dates:
            open_positions, current_equity, closed = _close_positions(open_positions, stale_date, current_equity)
            for row in closed:
                accepted.append({**row, "status": "TAKEN"})

        todays = data[data["entry_date"] == event_date].copy()
        if not todays.empty:
            todays["_score_sort"] = pd.to_numeric(todays.get("score", pd.Series(dtype=float)), errors="coerce").fillna(float("-inf"))
            todays = todays.sort_values(["_score_sort", "ticker"], ascending=[False, True])
            slots = max_positions - len(open_positions)
            for idx, row in todays.reset_index(drop=True).iterrows():
                base = row.drop(labels=["_score_sort"], errors="ignore").to_dict()
                if idx < slots:
                    open_positions.append(
                        {
                            **base,
                            "scenario": scenario,
                            "max_positions": max_positions,
                            "position_weight": weight,
                            "allocation": current_equity * weight,
                        }
                    )
                else:
                    skipped.append(
                        {
                            **base,
                            "scenario": scenario,
                            "max_positions": max_positions,
                            "position_weight": 0.0,
                            "allocation": 0.0,
                            "status": "SKIPPED_CAPACITY",
                        }
                    )

        open_positions, current_equity, closed = _close_positions(open_positions, event_date, current_equity)
        for row in closed:
            accepted.append({**row, "status": "TAKEN"})

        equity_rows.append(
            {
                "scenario": scenario,
                "max_positions": max_positions,
                "date": event_date.date().isoformat(),
                "equity": current_equity,
                "open_positions": len(open_positions),
                "event": "close",
            }
        )

    equity = pd.DataFrame(equity_rows).drop_duplicates(subset=["scenario", "max_positions", "date"], keep="last")
    equity["running_peak"] = equity["equity"].cummax()
    equity["drawdown"] = equity["equity"] / equity["running_peak"] - 1.0

    accepted_df = pd.DataFrame(accepted)
    skipped_df = pd.DataFrame(skipped)
    portfolio_trades = pd.concat([accepted_df, skipped_df], ignore_index=True, sort=False) if not skipped_df.empty else accepted_df
    if portfolio_trades.empty:
        portfolio_trades = pd.DataFrame()

    returns = pd.to_numeric(accepted_df.get("net_return", pd.Series(dtype=float)), errors="coerce").dropna()
    first_entry = pd.Timestamp(data["entry_date"].min())
    last_exit = pd.Timestamp(data["exit_date"].max())
    years = max((last_exit - first_entry).days / 365.25, 0.0)
    total_return = float(current_equity - 1.0)
    cagr = float(current_equity ** (1.0 / years) - 1.0) if years > 0 else None
    avg_open = _average_open_positions(accepted_df, first_entry, last_exit)
    summary = {
        "scenario": scenario,
        "max_positions": max_positions,
        "equity_method": "event_based_realized_on_exit_close",
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": float(equity["drawdown"].min()) if not equity.empty else 0.0,
        "trade_count_taken": int(len(accepted_df)),
        "trade_count_skipped_capacity": int(len(skipped_df)),
        "win_rate": float((returns > 0).mean()) if len(returns) else None,
        "profit_factor": _profit_factor(returns),
        "avg_return_per_trade": float(returns.mean()) if len(returns) else None,
        "average_open_positions": avg_open,
        "average_exposure": float(avg_open / max_positions) if max_positions > 0 else None,
        "start_date": first_entry.date().isoformat(),
        "end_date": last_exit.date().isoformat(),
    }
    return summary, equity, portfolio_trades


def _average_open_positions(accepted_df: pd.DataFrame, first_entry: pd.Timestamp, last_exit: pd.Timestamp) -> float:
    if accepted_df.empty or pd.isna(first_entry) or pd.isna(last_exit):
        return 0.0
    dates = pd.date_range(first_entry, last_exit, freq="D")
    if len(dates) == 0:
        return 0.0
    entries = pd.to_datetime(accepted_df["entry_date"], errors="coerce")
    exits = pd.to_datetime(accepted_df["exit_date"], errors="coerce")
    counts = []
    for day in dates:
        counts.append(int(((entries <= day) & (exits >= day)).sum()))
    return float(pd.Series(counts).mean())


def _table_md(df: pd.DataFrame, max_rows: int = 40) -> str:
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


def _verdict(summary_rows: list[dict[str, Any]]) -> tuple[str, str]:
    baseline = [r for r in summary_rows if r["scenario"] == "baseline"]
    if not baseline:
        return "NO_DATA", "No baseline simulations produced trades."
    viable = [
        r
        for r in baseline
        if isinstance(r.get("profit_factor"), (int, float))
        and r["profit_factor"] > 1.0
        and r["total_return"] > 0
    ]
    def _practical_score(row: dict[str, Any]) -> tuple[float, float, float]:
        total = int(row.get("trade_count_taken") or 0) + int(row.get("trade_count_skipped_capacity") or 0)
        skip_rate = (int(row.get("trade_count_skipped_capacity") or 0) / total) if total else 1.0
        drawdown = abs(float(row.get("max_drawdown") or 0.0))
        exposure = float(row.get("average_exposure") or 0.0)
        return (
            drawdown,
            skip_rate,
            abs(exposure - 0.4),
        )

    least_unrealistic = sorted(baseline, key=_practical_score)[0]
    bad_dd = [r for r in baseline if float(r.get("max_drawdown") or 0.0) < -0.35]
    if viable and len(bad_dd) < len(baseline):
        verdict = "SURVIVES_SANDBOX_ONLY"
    elif viable:
        verdict = "EDGE_SURVIVES_BUT_DRAWDOWN_UNACCEPTABLE"
    else:
        verdict = "DOES_NOT_SURVIVE_PORTFOLIO_CONSTRAINTS"
    reason = (
        f"viable_baseline_count={len(viable)}; "
        f"least_unrealistic_max_positions={least_unrealistic['max_positions']}; "
        f"least_unrealistic_total_return={least_unrealistic['total_return']}; "
        f"least_unrealistic_max_drawdown={least_unrealistic['max_drawdown']}; "
        f"baseline_drawdowns={[r['max_drawdown'] for r in baseline]}"
    )
    return verdict, reason


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    rows = pd.DataFrame(summary["simulations"])
    lines = [
        "# Relative Strength Pullback Portfolio Simulation",
        "",
        "- equity_method: event_based_realized_on_exit_close",
        "- position_weight: 1 / max_positions",
        "- capacity_sort: highest score first, then ticker",
        f"- verdict: **{summary['verdict']}**",
        "",
        "## Simulations",
        "",
        _table_md(
            rows[
                [
                    "scenario",
                    "max_positions",
                    "total_return",
                    "cagr",
                    "max_drawdown",
                    "trade_count_taken",
                    "trade_count_skipped_capacity",
                    "win_rate",
                    "profit_factor",
                    "avg_return_per_trade",
                    "average_open_positions",
                    "average_exposure",
                ]
            ],
            max_rows=80,
        ),
        "",
        "## Interpretation",
        "",
        summary["verdict_reason"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    data_dir: str | Path,
    output_dir: str | Path = "research_sandbox/results/relative_strength_pullback_portfolio",
    benchmark: str = "SPY",
    hold_days: int = 5,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    data_root = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trades = _build_trades(data_root, hold_days=hold_days, cost_bps=cost_bps)

    scenarios = ["baseline"]
    benchmark_path = _find_benchmark_path(data_root, benchmark)
    if benchmark_path is not None and not trades.empty:
        features = _benchmark_features(benchmark_path)
        trades = _join_features(trades, features)
        scenarios.extend(["exclude_high_vol", "low_mid_vol_uptrend_only"])

    summary_rows: list[dict[str, Any]] = []
    equity_frames: list[pd.DataFrame] = []
    trade_frames: list[pd.DataFrame] = []
    for scenario in scenarios:
        scenario_data = _scenario_trades(trades, scenario)
        for max_positions in [3, 5, 10, 20]:
            summary, equity, portfolio_trades = simulate_portfolio(scenario_data, max_positions=max_positions, scenario=scenario)
            summary_rows.append(summary)
            if not equity.empty:
                equity_frames.append(equity)
            if not portfolio_trades.empty:
                trade_frames.append(portfolio_trades)

    verdict, reason = _verdict(summary_rows)
    summary_doc = {
        "idea": "relative_strength_pullback",
        "data_dir": str(data_root),
        "hold_days": int(hold_days),
        "cost_bps": float(cost_bps),
        "benchmark": benchmark if benchmark_path is not None else None,
        "benchmark_path": str(benchmark_path) if benchmark_path is not None else None,
        "simulations": summary_rows,
        "verdict": verdict,
        "verdict_reason": reason,
    }

    equity_all = pd.concat(equity_frames, ignore_index=True) if equity_frames else pd.DataFrame()
    trades_all = pd.concat(trade_frames, ignore_index=True, sort=False) if trade_frames else pd.DataFrame()
    equity_all.to_csv(out_dir / "portfolio_equity.csv", index=False)
    trades_all.to_csv(out_dir / "portfolio_trades.csv", index=False)
    (out_dir / "portfolio_summary.json").write_text(
        json.dumps(_json_safe(summary_doc), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_report(out_dir / "portfolio_report.md", summary_doc)
    return summary_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run overlap-aware sandbox portfolio simulation.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="research_sandbox/results/relative_strength_pullback_portfolio")
    parser.add_argument("--benchmark", default="SPY", choices=["SPY", "QQQ"])
    parser.add_argument("--hold-days", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    args = parser.parse_args()
    summary = run(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        benchmark=args.benchmark,
        hold_days=args.hold_days,
        cost_bps=args.cost_bps,
    )
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
