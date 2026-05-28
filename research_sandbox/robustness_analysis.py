from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.data_loader import load_ohlcv_csv
from research_sandbox.ideas.relative_strength_pullback import generate_signals
from research_sandbox.metrics import summarize_trades, summarize_with_split
from research_sandbox.simple_backtest import backtest_signals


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


def _group_stats(df: pd.DataFrame, key: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if df.empty:
        return pd.DataFrame(
            columns=[key, "trade_count", "avg_return", "median_return", "win_rate", "profit_factor", "total_return"]
        )
    for value, group in df.groupby(key, dropna=False):
        returns = pd.to_numeric(group["net_return"], errors="coerce").dropna()
        row = {
            key: value,
            "trade_count": int(len(returns)),
            "avg_return": float(returns.mean()) if len(returns) else None,
            "median_return": float(returns.median()) if len(returns) else None,
            "win_rate": float((returns > 0).mean()) if len(returns) else None,
            "profit_factor": _profit_factor(returns),
            "total_return": float((1.0 + returns).prod() - 1.0) if len(returns) else None,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _build_trades(data_dir: Path, hold_days: int, cost_bps: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    trade_frames: list[pd.DataFrame] = []
    skipped_frames: list[pd.DataFrame] = []
    for path in sorted(p for p in data_dir.glob("*.csv") if p.is_file()):
        ohlcv = load_ohlcv_csv(path)
        if ohlcv.empty:
            continue
        signals = generate_signals(ohlcv, params=None)
        trades, skipped = backtest_signals(ohlcv, signals, hold_days=hold_days, cost_bps=cost_bps)
        if not trades.empty:
            trade_frames.append(trades)
        if not skipped.empty:
            skipped_frames.append(skipped)
    trades_all = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    skipped_all = pd.concat(skipped_frames, ignore_index=True) if skipped_frames else pd.DataFrame()
    return trades_all, skipped_all


def _summarize_run(data_dir: Path, hold_days: int, cost_bps: float) -> dict[str, Any]:
    trades, skipped = _build_trades(data_dir, hold_days=hold_days, cost_bps=cost_bps)
    summary = summarize_with_split(trades, skipped_count=len(skipped))
    summary["hold_days"] = int(hold_days)
    summary["cost_bps"] = float(cost_bps)
    return summary


def _table_md(df: pd.DataFrame, max_rows: int = 12) -> str:
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).copy()

    def _fmt(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        if isinstance(value, dict):
            return json.dumps(_json_safe(value), sort_keys=True)
        return str(value)

    columns = [str(c) for c in view.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]) for c in view.columns) + " |")
    return "\n".join(lines)


def _write_report(
    path: Path,
    per_ticker: pd.DataFrame,
    yearly: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    concentration = summary["concentration"]
    lines = [
        "# Relative Strength Pullback Robustness",
        "",
        "## Baseline",
        "",
        _table_md(pd.DataFrame([summary["baseline"]])),
        "",
        "## Per-Ticker Performance",
        "",
        _table_md(per_ticker.sort_values("total_return", ascending=False)),
        "",
        "## Yearly Performance",
        "",
        _table_md(yearly.sort_values("year")),
        "",
        "## Concentration",
        "",
        f"- overall_pf_after_removing_top_5_tickers: {concentration['pf_after_removing_top_5_tickers']}",
        f"- overall_pf_after_removing_bottom_5_tickers: {concentration['pf_after_removing_bottom_5_tickers']}",
        "",
        "### Top 10 Tickers By Total PnL",
        "",
        _table_md(pd.DataFrame(concentration["top_10_tickers_by_total_pnl"])),
        "",
        "### Bottom 10 Tickers By Total PnL",
        "",
        _table_md(pd.DataFrame(concentration["bottom_10_tickers_by_total_pnl"])),
        "",
        "## Hold-Days Robustness",
        "",
        _table_md(pd.DataFrame(summary["hold_days_robustness"])),
        "",
        "## Cost Robustness",
        "",
        _table_md(pd.DataFrame(summary["cost_robustness"])),
        "",
        "## Chronological Split Robustness",
        "",
        _table_md(pd.DataFrame(summary["split_robustness"])),
        "",
        "## Verdict",
        "",
        f"**{summary['verdict']}**",
        "",
        summary["verdict_reason"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _verdict(summary: dict[str, Any], yearly: pd.DataFrame, per_ticker: pd.DataFrame) -> tuple[str, str]:
    baseline_pf = summary["baseline"].get("profit_factor")
    pf_after_top = summary["concentration"].get("pf_after_removing_top_5_tickers")
    high_cost = next((r for r in summary["cost_robustness"] if r["cost_bps"] == 30.0), {})
    hold_rows = summary["hold_days_robustness"]
    split_rows = summary["split_robustness"]

    yearly_pf = pd.to_numeric(yearly.get("profit_factor", pd.Series(dtype=float)), errors="coerce").dropna()
    ticker_pf = pd.to_numeric(per_ticker.get("profit_factor", pd.Series(dtype=float)), errors="coerce").dropna()
    positive_year_share = float((yearly_pf > 1.0).mean()) if len(yearly_pf) else 0.0
    positive_ticker_share = float((ticker_pf > 1.0).mean()) if len(ticker_pf) else 0.0
    hold_pf_min = min((float(r["profit_factor"]) for r in hold_rows if isinstance(r.get("profit_factor"), (int, float))), default=0.0)
    test_pf_min = min((float(r["test_profit_factor"]) for r in split_rows if isinstance(r.get("test_profit_factor"), (int, float))), default=0.0)
    high_cost_pf = high_cost.get("profit_factor")

    reasons = [
        f"baseline_pf={baseline_pf}",
        f"pf_after_removing_top_5={pf_after_top}",
        f"cost_30bps_pf={high_cost_pf}",
        f"min_hold_days_pf={hold_pf_min}",
        f"min_split_test_pf={test_pf_min}",
        f"positive_year_share={positive_year_share:.2f}",
        f"positive_ticker_share={positive_ticker_share:.2f}",
    ]

    if (
        isinstance(baseline_pf, (int, float))
        and baseline_pf > 1.05
        and isinstance(pf_after_top, (int, float))
        and pf_after_top > 1.0
        and isinstance(high_cost_pf, (int, float))
        and high_cost_pf > 1.0
        and hold_pf_min > 1.0
        and test_pf_min > 1.0
        and positive_year_share >= 0.6
        and positive_ticker_share >= 0.5
    ):
        return "ROBUST", "; ".join(reasons)

    if (
        isinstance(baseline_pf, (int, float))
        and baseline_pf > 1.0
        and isinstance(high_cost_pf, (int, float))
        and high_cost_pf > 0.95
        and positive_year_share >= 0.4
    ):
        return "WEAK", "; ".join(reasons)

    return "REJECT", "; ".join(reasons)


def run(
    data_dir: str | Path,
    output_dir: str | Path = "research_sandbox/results/relative_strength_pullback_robustness",
) -> dict[str, Any]:
    data_root = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_trades, baseline_skipped = _build_trades(data_root, hold_days=5, cost_bps=10)
    baseline_trades = baseline_trades.copy()
    baseline_trades["signal_date"] = pd.to_datetime(baseline_trades["signal_date"], errors="coerce")
    baseline_trades["year"] = baseline_trades["signal_date"].dt.year

    per_ticker = _group_stats(baseline_trades, "ticker").sort_values("total_return", ascending=False)
    yearly = _group_stats(baseline_trades, "year").drop(columns=["total_return"], errors="ignore").sort_values("year")

    ticker_pnl = (
        baseline_trades.assign(net_return=pd.to_numeric(baseline_trades["net_return"], errors="coerce"))
        .groupby("ticker", as_index=False)["net_return"]
        .sum()
        .rename(columns={"net_return": "total_pnl"})
        .sort_values("total_pnl", ascending=False)
    )
    top_10 = ticker_pnl.head(10)
    bottom_10 = ticker_pnl.tail(10).sort_values("total_pnl")
    top_5_tickers = set(top_10.head(5)["ticker"])
    bottom_5_tickers = set(bottom_10.head(5)["ticker"])
    pf_without_top_5 = _profit_factor(baseline_trades.loc[~baseline_trades["ticker"].isin(top_5_tickers), "net_return"])
    pf_without_bottom_5 = _profit_factor(baseline_trades.loc[~baseline_trades["ticker"].isin(bottom_5_tickers), "net_return"])

    hold_days_rows = []
    for hold_days in [3, 5, 10, 15]:
        s = _summarize_run(data_root, hold_days=hold_days, cost_bps=10)
        hold_days_rows.append(
            {
                "hold_days": hold_days,
                "trade_count": s["trade_count"],
                "avg_return": s["avg_return"],
                "median_return": s["median_return"],
                "profit_factor": s["profit_factor"],
                "max_drawdown": s["max_drawdown"],
            }
        )

    cost_rows = []
    for cost_bps in [5, 10, 20, 30]:
        s = _summarize_run(data_root, hold_days=5, cost_bps=cost_bps)
        cost_rows.append(
            {
                "cost_bps": float(cost_bps),
                "trade_count": s["trade_count"],
                "avg_return": s["avg_return"],
                "median_return": s["median_return"],
                "profit_factor": s["profit_factor"],
                "max_drawdown": s["max_drawdown"],
            }
        )

    split_rows = []
    for train_fraction in [0.6, 0.7, 0.8]:
        s = summarize_with_split(baseline_trades, skipped_count=len(baseline_skipped), train_fraction=train_fraction)
        split_rows.append(
            {
                "train_fraction": train_fraction,
                "train_trade_count": s["train"]["trade_count"],
                "train_profit_factor": s["train"]["profit_factor"],
                "test_trade_count": s["test"]["trade_count"],
                "test_profit_factor": s["test"]["profit_factor"],
                "test_avg_return": s["test"]["avg_return"],
                "test_median_return": s["test"]["median_return"],
            }
        )

    summary: dict[str, Any] = {
        "idea": "relative_strength_pullback",
        "data_dir": str(data_root),
        "baseline": summarize_with_split(baseline_trades, skipped_count=len(baseline_skipped)),
        "concentration": {
            "top_10_tickers_by_total_pnl": top_10.to_dict(orient="records"),
            "bottom_10_tickers_by_total_pnl": bottom_10.to_dict(orient="records"),
            "pf_after_removing_top_5_tickers": pf_without_top_5,
            "pf_after_removing_bottom_5_tickers": pf_without_bottom_5,
        },
        "hold_days_robustness": hold_days_rows,
        "cost_robustness": cost_rows,
        "split_robustness": split_rows,
    }
    verdict, reason = _verdict(summary, yearly, per_ticker)
    summary["verdict"] = verdict
    summary["verdict_reason"] = reason

    per_ticker.to_csv(out_dir / "per_ticker.csv", index=False)
    yearly.to_csv(out_dir / "yearly.csv", index=False)
    (out_dir / "robustness_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_report(out_dir / "robustness_report.md", per_ticker, yearly, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze relative_strength_pullback robustness.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--output-dir",
        default="research_sandbox/results/relative_strength_pullback_robustness",
    )
    args = parser.parse_args()
    summary = run(data_dir=args.data_dir, output_dir=args.output_dir)
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
