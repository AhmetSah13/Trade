from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.data_loader import load_ohlcv_csv
from research_sandbox.ideas.relative_strength_pullback import generate_signals
from research_sandbox.metrics import summarize_with_split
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


def _stats(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {
            "trade_count": 0,
            "avg_return": None,
            "median_return": None,
            "win_rate": None,
            "profit_factor": None,
        }
    returns = pd.to_numeric(df["net_return"], errors="coerce").dropna()
    return {
        "trade_count": int(len(returns)),
        "avg_return": float(returns.mean()) if len(returns) else None,
        "median_return": float(returns.median()) if len(returns) else None,
        "win_rate": float((returns > 0).mean()) if len(returns) else None,
        "profit_factor": _profit_factor(returns),
    }


def _group_stats(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if df.empty:
        return pd.DataFrame(columns=[*keys, "trade_count", "avg_return", "median_return", "win_rate", "profit_factor"])
    for group_key, group in df.groupby(keys, dropna=False):
        values = group_key if isinstance(group_key, tuple) else (group_key,)
        row = {key: value for key, value in zip(keys, values)}
        row.update(_stats(group))
        rows.append(row)
    return pd.DataFrame(rows)


def _build_trades(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    trade_frames: list[pd.DataFrame] = []
    skipped_frames: list[pd.DataFrame] = []
    for path in sorted(p for p in data_dir.glob("*.csv") if p.is_file()):
        ohlcv = load_ohlcv_csv(path)
        if ohlcv.empty:
            continue
        signals = generate_signals(ohlcv, params=None)
        trades, skipped = backtest_signals(ohlcv, signals, hold_days=5, cost_bps=10)
        if not trades.empty:
            trade_frames.append(trades)
        if not skipped.empty:
            skipped_frames.append(skipped)
    trades_all = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    skipped_all = pd.concat(skipped_frames, ignore_index=True) if skipped_frames else pd.DataFrame()
    return trades_all, skipped_all


def _find_benchmark_path(data_dir: Path, benchmark: str) -> Path | None:
    candidates = [
        data_dir.parent / "benchmarks" / f"{benchmark}.csv",
        data_dir / f"{benchmark}.csv",
        Path("data") / "market_data" / "benchmarks" / f"{benchmark}.csv",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def _benchmark_regime(benchmark_path: Path) -> pd.DataFrame:
    bench = load_ohlcv_csv(benchmark_path)
    if bench.empty:
        return pd.DataFrame(columns=["signal_date", "benchmark_close", "benchmark_200dma", "regime"])
    bench = bench.sort_values("date").copy()
    bench["benchmark_200dma"] = bench["close"].rolling(200, min_periods=200).mean().shift(1)
    bench["regime"] = "unknown"
    known = bench["benchmark_200dma"].notna()
    bench.loc[known & (bench["close"] > bench["benchmark_200dma"]), "regime"] = "bull"
    bench.loc[known & (bench["close"] <= bench["benchmark_200dma"]), "regime"] = "bear"
    return bench.rename(columns={"date": "signal_date", "close": "benchmark_close"})[
        ["signal_date", "benchmark_close", "benchmark_200dma", "regime"]
    ]


def _join_regime(trades: pd.DataFrame, regimes: pd.DataFrame) -> pd.DataFrame:
    out = trades.copy()
    out["signal_date"] = pd.to_datetime(out["signal_date"], errors="coerce")
    out["year"] = out["signal_date"].dt.year
    regimes = regimes.copy()
    regimes["signal_date"] = pd.to_datetime(regimes["signal_date"], errors="coerce")
    out = out.merge(regimes, on="signal_date", how="left")
    out["regime"] = out["regime"].fillna("unknown")
    return out


def _yearly_pf(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    if df.empty:
        return rows
    for year, group in df.groupby("year"):
        rows.append({"year": int(year), "trade_count": int(len(group)), "profit_factor": _profit_factor(group["net_return"])})
    return rows


def _split_pf(df: pd.DataFrame, skipped_count: int) -> dict[str, Any]:
    summary = summarize_with_split(df, skipped_count=skipped_count)
    return {
        "train_profit_factor": summary["train"]["profit_factor"],
        "test_profit_factor": summary["test"]["profit_factor"],
        "train_trade_count": summary["train"]["trade_count"],
        "test_trade_count": summary["test"]["trade_count"],
    }


def _table_md(df: pd.DataFrame, max_rows: int = 20) -> str:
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


def _verdict(summary: dict[str, Any]) -> tuple[str, str]:
    baseline_pf = summary["baseline"]["profit_factor"]
    bull_pf = summary["bull_only"]["profit_factor"]
    baseline_2022_pf = summary["year_2022"]["baseline_profit_factor"]
    bull_2022_pf = summary["year_2022"]["bull_only_profit_factor"]
    preserved = summary["bull_only"]["trade_count"] / summary["baseline"]["trade_count"] if summary["baseline"]["trade_count"] else 0.0
    bull_test_pf = summary["bull_only_train_test"]["test_profit_factor"]
    removed_2022 = summary["year_2022"]["removed_trades"]
    bear_loss_share = summary["year_2022"]["bear_loss_share"]

    reasons = (
        f"baseline_pf={baseline_pf}; bull_pf={bull_pf}; baseline_2022_pf={baseline_2022_pf}; "
        f"bull_2022_pf={bull_2022_pf}; preserved_trade_share={preserved:.2f}; "
        f"bull_test_pf={bull_test_pf}; removed_2022_trades={removed_2022}; "
        f"bear_loss_share_2022={bear_loss_share}"
    )
    if (
        isinstance(bull_pf, (int, float))
        and isinstance(baseline_pf, (int, float))
        and bull_pf > baseline_pf
        and isinstance(bull_2022_pf, (int, float))
        and isinstance(baseline_2022_pf, (int, float))
        and bull_2022_pf > baseline_2022_pf
        and preserved >= 0.55
        and isinstance(bull_test_pf, (int, float))
        and bull_test_pf > 1.0
    ):
        return "WORTH_OPTIONAL_SANDBOX_PARAMETER", reasons
    return "NOT_ENOUGH_EVIDENCE", reasons


def _write_report(
    path: Path,
    regime_perf: pd.DataFrame,
    regime_by_year: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    lines = [
        "# Relative Strength Pullback Regime Sensitivity",
        "",
        f"- benchmark: {summary['benchmark']}",
        f"- benchmark_path: {summary['benchmark_path']}",
        f"- verdict: **{summary['verdict']}**",
        "",
        "## Baseline vs Bull-Only",
        "",
        _table_md(pd.DataFrame([{"sample": "baseline", **summary["baseline"]}, {"sample": "bull_only", **summary["bull_only"]}])),
        "",
        "## Performance By Regime",
        "",
        _table_md(regime_perf),
        "",
        "## Yearly Regime Breakdown",
        "",
        _table_md(regime_by_year, max_rows=40),
        "",
        "## Yearly PF Comparison",
        "",
        _table_md(pd.DataFrame(summary["yearly_pf_comparison"]), max_rows=20),
        "",
        "## 2022 Inspection",
        "",
        _table_md(pd.DataFrame([summary["year_2022"]])),
        "",
        "## Train/Test PF",
        "",
        _table_md(pd.DataFrame([{"sample": "baseline", **summary["baseline_train_test"]}, {"sample": "bull_only", **summary["bull_only_train_test"]}])),
        "",
        "## Interpretation",
        "",
        summary["verdict_reason"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    data_dir: str | Path,
    output_dir: str | Path = "research_sandbox/results/relative_strength_pullback_regime",
    benchmark: str = "SPY",
) -> dict[str, Any]:
    data_root = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmark_path = _find_benchmark_path(data_root, benchmark)
    trades, skipped = _build_trades(data_root)
    if benchmark_path is None:
        summary = {
            "idea": "relative_strength_pullback",
            "benchmark": benchmark,
            "benchmark_available": False,
            "benchmark_path": None,
            "error": f"{benchmark}.csv not found near {data_root}",
        }
        (out_dir / "regime_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        pd.DataFrame().to_csv(out_dir / "regime_by_year.csv", index=False)
        (out_dir / "regime_report.md").write_text("# Regime Sensitivity\n\nBenchmark data not available.\n", encoding="utf-8")
        return summary

    regimes = _benchmark_regime(benchmark_path)
    joined = _join_regime(trades, regimes)
    bull_only = joined[joined["regime"] == "bull"].copy()
    baseline_summary = summarize_with_split(joined, skipped_count=len(skipped))
    bull_summary = summarize_with_split(bull_only, skipped_count=0)

    regime_perf = _group_stats(joined, ["regime"]).sort_values("regime")
    regime_by_year = _group_stats(joined, ["year", "regime"]).sort_values(["year", "regime"])

    baseline_year_pf = pd.DataFrame(_yearly_pf(joined)).rename(columns={"profit_factor": "baseline_profit_factor", "trade_count": "baseline_trade_count"})
    bull_year_pf = pd.DataFrame(_yearly_pf(bull_only)).rename(columns={"profit_factor": "bull_only_profit_factor", "trade_count": "bull_only_trade_count"})
    yearly_pf = baseline_year_pf.merge(bull_year_pf, on="year", how="outer").sort_values("year")

    trades_2022 = joined[joined["year"] == 2022]
    bull_2022 = bull_only[bull_only["year"] == 2022]
    bear_2022 = trades_2022[trades_2022["regime"] == "bear"]
    losses_2022 = trades_2022.loc[pd.to_numeric(trades_2022["net_return"], errors="coerce") < 0, "net_return"].abs().sum()
    bear_losses_2022 = bear_2022.loc[pd.to_numeric(bear_2022["net_return"], errors="coerce") < 0, "net_return"].abs().sum()
    bear_loss_share = float(bear_losses_2022 / losses_2022) if losses_2022 else None

    summary: dict[str, Any] = {
        "idea": "relative_strength_pullback",
        "benchmark": benchmark,
        "benchmark_available": True,
        "benchmark_path": str(benchmark_path),
        "regime_definition": "bull when benchmark_close > shifted_200dma, bear when benchmark_close <= shifted_200dma",
        "baseline": {
            k: baseline_summary[k]
            for k in ["trade_count", "avg_return", "median_return", "win_rate", "profit_factor", "max_drawdown"]
        },
        "bull_only": {
            k: bull_summary[k]
            for k in ["trade_count", "avg_return", "median_return", "win_rate", "profit_factor", "max_drawdown"]
        },
        "baseline_train_test": _split_pf(joined, skipped_count=len(skipped)),
        "bull_only_train_test": _split_pf(bull_only, skipped_count=0),
        "yearly_pf_comparison": yearly_pf.to_dict(orient="records"),
        "year_2022": {
            "baseline_profit_factor": _profit_factor(trades_2022["net_return"]),
            "bull_only_profit_factor": _profit_factor(bull_2022["net_return"]),
            "bear_profit_factor": _profit_factor(bear_2022["net_return"]),
            "baseline_trade_count": int(len(trades_2022)),
            "bull_only_trade_count": int(len(bull_2022)),
            "bear_trade_count": int(len(bear_2022)),
            "removed_trades": int(len(trades_2022) - len(bull_2022)),
            "bear_loss_share": bear_loss_share,
        },
    }
    verdict, reason = _verdict(summary)
    summary["verdict"] = verdict
    summary["verdict_reason"] = reason

    regime_by_year.to_csv(out_dir / "regime_by_year.csv", index=False)
    (out_dir / "regime_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_report(out_dir / "regime_report.md", regime_perf, regime_by_year, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze benchmark regime sensitivity for relative_strength_pullback.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="research_sandbox/results/relative_strength_pullback_regime")
    parser.add_argument("--benchmark", default="SPY", choices=["SPY", "QQQ"])
    args = parser.parse_args()
    summary = run(data_dir=args.data_dir, output_dir=args.output_dir, benchmark=args.benchmark)
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

