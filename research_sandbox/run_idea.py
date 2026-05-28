from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.data_loader import load_ohlcv_csv
from research_sandbox.metrics import summarize_with_split
from research_sandbox.simple_backtest import backtest_signals


SUPPORTED_IDEAS = {
    "benchmark_aware_gap_up_continuation",
    "benchmark_relative_momentum_acceleration",
    "benchmark_relative_strength_pullback",
    "example_breakout_20d",
    "gap_down_reversal",
    "pead_positive_surprise",
    "pead_positive_surprise_reaction",
    "relative_strength_pullback",
}
BENCHMARK_REQUIRED_IDEAS = {
    "benchmark_aware_gap_up_continuation",
    "benchmark_relative_momentum_acceleration",
    "benchmark_relative_strength_pullback",
}


def _load_idea(name: str):
    if name == "example_breakout_20d":
        from research_sandbox.ideas.example_breakout_20d import generate_signals

        return generate_signals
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


def _write_report(path: Path, idea: str, summary: dict[str, Any], trades_path: Path, skipped_path: Path | None) -> None:
    lines = [
        f"# Research Sandbox Report: {idea}",
        "",
        "## Summary",
        "",
    ]
    for key in [
        "trade_count",
        "avg_return",
        "median_return",
        "win_rate",
        "profit_factor",
        "max_drawdown",
        "exposure_days",
        "skipped_count",
    ]:
        lines.append(f"- {key}: {summary.get(key)}")
    lines.extend(["", "## Outputs", "", f"- trades_csv: {trades_path}"])
    if skipped_path is not None:
        lines.append(f"- skipped_trades_csv: {skipped_path}")
    lines.extend(["", "## Train/Test", "", f"- train: {summary.get('train')}", f"- test: {summary.get('test')}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    data_dir: str | Path,
    idea: str,
    hold_days: int,
    cost_bps: float,
    output_dir: str | Path = "research_sandbox/results",
    max_tickers: int | None = None,
    benchmark: str | None = None,
    earnings_file: str | Path | None = "data/earnings.csv",
) -> dict[str, Any]:
    if idea not in SUPPORTED_IDEAS:
        raise ValueError(f"Unsupported idea: {idea}. Supported ideas: {sorted(SUPPORTED_IDEAS)}")

    root = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_signals = _load_idea(idea)
    benchmark_df: pd.DataFrame | None = None
    benchmark_path: Path | None = None
    if idea in BENCHMARK_REQUIRED_IDEAS:
        if benchmark is None:
            raise ValueError(f"{idea} requires --benchmark SPY or --benchmark QQQ")
        benchmark_path = _find_benchmark_path(root, benchmark)
        if benchmark_path is None:
            raise ValueError(f"Benchmark CSV not found for {benchmark}")
        benchmark_df = load_ohlcv_csv(benchmark_path)
        if benchmark_df.empty:
            raise ValueError(f"Benchmark CSV loaded empty: {benchmark_path}")

    paths = sorted(p for p in root.glob("*.csv") if p.is_file())
    if max_tickers is not None:
        paths = paths[: int(max_tickers)]

    trade_frames: list[pd.DataFrame] = []
    skipped_frames: list[pd.DataFrame] = []
    for path in paths:
        ohlcv = load_ohlcv_csv(path)
        if ohlcv.empty:
            continue
        params: dict[str, Any] = {}
        if benchmark_df is not None:
            params.update({"benchmark": benchmark_df, "benchmark_name": benchmark})
        if idea in {"pead_positive_surprise", "pead_positive_surprise_reaction"}:
            if earnings_file is None:
                raise ValueError(f"{idea} requires --earnings-file.")
            params["earnings_file"] = str(Path(earnings_file))
        signals = generate_signals(ohlcv, params=params)
        trades, skipped = backtest_signals(ohlcv, signals, hold_days=hold_days, cost_bps=cost_bps)
        if not trades.empty:
            trade_frames.append(trades)
        if not skipped.empty:
            skipped_frames.append(skipped)

    trades_all = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    skipped_all = pd.concat(skipped_frames, ignore_index=True) if skipped_frames else pd.DataFrame()
    summary = summarize_with_split(trades_all, skipped_count=len(skipped_all))
    summary.update(
        {
            "idea": idea,
            "data_dir": str(root),
            "csv_files_seen": len(paths),
            "hold_days": int(hold_days),
            "cost_bps": float(cost_bps),
            "benchmark": benchmark if benchmark_path is not None else None,
            "benchmark_path": str(benchmark_path) if benchmark_path is not None else None,
            "earnings_file": (
                str(Path(earnings_file))
                if idea in {"pead_positive_surprise", "pead_positive_surprise_reaction"} and earnings_file is not None
                else None
            ),
        }
    )

    trades_path = out_dir / "trades.csv"
    skipped_path = out_dir / "skipped_trades.csv"
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"

    trades_all.to_csv(trades_path, index=False)
    skipped_written: Path | None = None
    if not skipped_all.empty:
        skipped_all.to_csv(skipped_path, index=False)
        skipped_written = skipped_path
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False), encoding="utf-8")
    _write_report(report_path, idea, summary, trades_path, skipped_written)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a standalone research sandbox idea.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--idea", required=True, choices=sorted(SUPPORTED_IDEAS))
    parser.add_argument("--hold-days", type=int, required=True)
    parser.add_argument("--cost-bps", type=float, required=True)
    parser.add_argument("--max-tickers", type=int, default=None)
    parser.add_argument("--output-dir", default="research_sandbox/results")
    parser.add_argument("--benchmark", choices=["SPY", "QQQ"], default=None)
    parser.add_argument("--earnings-file", default="data/earnings.csv")
    args = parser.parse_args()

    summary = run(
        data_dir=args.data_dir,
        idea=args.idea,
        hold_days=args.hold_days,
        cost_bps=args.cost_bps,
        output_dir=args.output_dir,
        max_tickers=args.max_tickers,
        benchmark=args.benchmark,
        earnings_file=args.earnings_file,
    )
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
