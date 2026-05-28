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


def _stats_with_drawdown(df: pd.DataFrame, skipped_count: int = 0) -> dict[str, Any]:
    summary = summarize_with_split(df, skipped_count=skipped_count)
    return {
        "trade_count": summary["trade_count"],
        "avg_return": summary["avg_return"],
        "median_return": summary["median_return"],
        "win_rate": summary["win_rate"],
        "profit_factor": summary["profit_factor"],
        "max_drawdown": summary["max_drawdown"],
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


def _benchmark_features(benchmark_path: Path) -> pd.DataFrame:
    bench = load_ohlcv_csv(benchmark_path)
    if bench.empty:
        return pd.DataFrame(columns=["signal_date", "vol_regime", "trend_regime"])
    bench = bench.sort_values("date").copy()
    bench["daily_return"] = bench["close"].pct_change()
    bench["realized_vol_20"] = bench["daily_return"].rolling(20, min_periods=20).std().shift(1)
    known_vol = bench["realized_vol_20"].dropna()
    low_cut = float(known_vol.quantile(1 / 3)) if not known_vol.empty else None
    high_cut = float(known_vol.quantile(2 / 3)) if not known_vol.empty else None
    bench["vol_regime"] = "unknown"
    if low_cut is not None and high_cut is not None:
        bench.loc[bench["realized_vol_20"] <= low_cut, "vol_regime"] = "low_vol"
        bench.loc[(bench["realized_vol_20"] > low_cut) & (bench["realized_vol_20"] <= high_cut), "vol_regime"] = "mid_vol"
        bench.loc[bench["realized_vol_20"] > high_cut, "vol_regime"] = "high_vol"

    bench["bench_ret_20"] = (bench["close"] / bench["close"].shift(20) - 1.0).shift(1)
    bench["bench_ret_60"] = (bench["close"] / bench["close"].shift(60) - 1.0).shift(1)
    bench["bench_200dma"] = bench["close"].rolling(200, min_periods=200).mean().shift(1)
    bench["distance_200dma"] = bench["close"].shift(1) / bench["bench_200dma"] - 1.0
    bench["trend_regime"] = "unknown"

    known = bench["bench_ret_20"].notna() & bench["bench_ret_60"].notna()
    strong = known & (bench["bench_ret_20"] > 0.03) & (bench["bench_ret_60"] > 0.06)
    weak = known & (bench["bench_ret_20"] > 0.0) & (bench["bench_ret_60"] > 0.0) & ~strong
    down = known & (bench["bench_ret_20"] < 0.0) & (bench["bench_ret_60"] < 0.0)
    mixed = known & ~(strong | weak | down)
    bench.loc[strong, "trend_regime"] = "strong_uptrend"
    bench.loc[weak, "trend_regime"] = "weak_uptrend"
    bench.loc[down, "trend_regime"] = "downtrend"
    bench.loc[mixed, "trend_regime"] = "unstable_mixed"

    return bench.rename(columns={"date": "signal_date", "close": "benchmark_close"})[
        [
            "signal_date",
            "benchmark_close",
            "realized_vol_20",
            "vol_regime",
            "bench_ret_20",
            "bench_ret_60",
            "bench_200dma",
            "distance_200dma",
            "trend_regime",
        ]
    ]


def _join_features(trades: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    out = trades.copy()
    out["signal_date"] = pd.to_datetime(out["signal_date"], errors="coerce")
    out["year"] = out["signal_date"].dt.year
    features = features.copy()
    features["signal_date"] = pd.to_datetime(features["signal_date"], errors="coerce")
    out = out.merge(features, on="signal_date", how="left")
    out["vol_regime"] = out["vol_regime"].fillna("unknown")
    out["trend_regime"] = out["trend_regime"].fillna("unknown")
    return out


def _year_pf(df: pd.DataFrame, year: int) -> float | None:
    return _profit_factor(df.loc[df["year"] == year, "net_return"])


def _split_pf(df: pd.DataFrame, skipped_count: int = 0) -> dict[str, Any]:
    summary = summarize_with_split(df, skipped_count=skipped_count)
    return {
        "train_profit_factor": summary["train"]["profit_factor"],
        "test_profit_factor": summary["test"]["profit_factor"],
        "train_trade_count": summary["train"]["trade_count"],
        "test_trade_count": summary["test"]["trade_count"],
    }


def _filter_rows(joined: pd.DataFrame) -> list[dict[str, Any]]:
    filters = {
        "baseline": pd.Series(True, index=joined.index),
        "exclude_high_vol": joined["vol_regime"] != "high_vol",
        "exclude_downtrend": joined["trend_regime"] != "downtrend",
        "exclude_high_vol_or_downtrend": (joined["vol_regime"] != "high_vol") & (joined["trend_regime"] != "downtrend"),
        "low_mid_vol_and_uptrend": joined["vol_regime"].isin(["low_vol", "mid_vol"])
        & joined["trend_regime"].isin(["weak_uptrend", "strong_uptrend"]),
    }
    rows: list[dict[str, Any]] = []
    for name, mask in filters.items():
        subset = joined.loc[mask].copy()
        row = {"filter": name, **_stats_with_drawdown(subset), "year_2022_profit_factor": _year_pf(subset, 2022)}
        row.update(_split_pf(subset))
        rows.append(row)
    return rows


def _table_md(df: pd.DataFrame, max_rows: int = 24) -> str:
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
    rows = {row["filter"]: row for row in summary["filter_tests"]}
    baseline = rows["baseline"]
    exclude_combo = rows["exclude_high_vol_or_downtrend"]
    uptrend = rows["low_mid_vol_and_uptrend"]
    preserved_combo = exclude_combo["trade_count"] / baseline["trade_count"] if baseline["trade_count"] else 0.0
    preserved_uptrend = uptrend["trade_count"] / baseline["trade_count"] if baseline["trade_count"] else 0.0
    high_vol_2022 = summary["year_2022"]["high_vol_profit_factor"]
    non_high_vol_2022 = summary["year_2022"]["non_high_vol_profit_factor"]
    high_vol_loss_share = summary["year_2022"]["high_vol_loss_share"]
    downtrend_loss_share = summary["year_2022"]["downtrend_loss_share"]
    reasons = (
        f"baseline_pf={baseline['profit_factor']}; exclude_high_vol_or_downtrend_pf={exclude_combo['profit_factor']}; "
        f"exclude_combo_2022_pf={exclude_combo['year_2022_profit_factor']}; preserved_combo={preserved_combo:.2f}; "
        f"low_mid_uptrend_pf={uptrend['profit_factor']}; low_mid_uptrend_2022_pf={uptrend['year_2022_profit_factor']}; "
        f"preserved_low_mid_uptrend={preserved_uptrend:.2f}; high_vol_2022_pf={high_vol_2022}; "
        f"non_high_vol_2022_pf={non_high_vol_2022}; high_vol_loss_share_2022={high_vol_loss_share}; "
        f"downtrend_loss_share_2022={downtrend_loss_share}"
    )
    if (
        isinstance(exclude_combo["profit_factor"], (int, float))
        and exclude_combo["profit_factor"] > baseline["profit_factor"]
        and isinstance(exclude_combo["year_2022_profit_factor"], (int, float))
        and exclude_combo["year_2022_profit_factor"] > baseline["year_2022_profit_factor"]
        and preserved_combo >= 0.5
        and isinstance(exclude_combo["test_profit_factor"], (int, float))
        and exclude_combo["test_profit_factor"] > 1.0
    ):
        return "USEFUL_OPTIONAL_SANDBOX_FILTER", reasons
    if (
        isinstance(uptrend["profit_factor"], (int, float))
        and uptrend["profit_factor"] > baseline["profit_factor"]
        and preserved_uptrend >= 0.35
        and isinstance(uptrend["test_profit_factor"], (int, float))
        and uptrend["test_profit_factor"] > 1.0
    ):
        return "PROMISING_BUT_TRADE_REDUCING", reasons
    return "NOT_USEFUL_AS_SIMPLE_FILTER", reasons


def _write_report(
    path: Path,
    by_bucket: pd.DataFrame,
    by_year: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    lines = [
        "# Relative Strength Pullback Volatility/Trend Sensitivity",
        "",
        f"- benchmark: {summary['benchmark']}",
        f"- benchmark_path: {summary['benchmark_path']}",
        f"- verdict: **{summary['verdict']}**",
        "",
        "## Filter Tests",
        "",
        _table_md(pd.DataFrame(summary["filter_tests"])),
        "",
        "## 2022 Inspection",
        "",
        _table_md(pd.DataFrame([summary["year_2022"]])),
        "",
        "## By Bucket",
        "",
        _table_md(by_bucket, max_rows=60),
        "",
        "## Year x Vol Regime",
        "",
        _table_md(by_year, max_rows=60),
        "",
        "## Interpretation",
        "",
        summary["verdict_reason"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    data_dir: str | Path,
    output_dir: str | Path = "research_sandbox/results/relative_strength_pullback_vol_trend",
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
        (out_dir / "vol_trend_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        pd.DataFrame().to_csv(out_dir / "vol_trend_by_bucket.csv", index=False)
        pd.DataFrame().to_csv(out_dir / "vol_trend_by_year.csv", index=False)
        (out_dir / "vol_trend_report.md").write_text("# Vol/Trend Sensitivity\n\nBenchmark data not available.\n", encoding="utf-8")
        return summary

    features = _benchmark_features(benchmark_path)
    joined = _join_features(trades, features)
    by_vol = _group_stats(joined, ["vol_regime"]).assign(bucket_type="vol_regime")
    by_trend = _group_stats(joined, ["trend_regime"]).assign(bucket_type="trend_regime")
    by_cross = _group_stats(joined, ["vol_regime", "trend_regime"]).assign(bucket_type="vol_x_trend")
    by_bucket = pd.concat([by_vol, by_trend, by_cross], ignore_index=True, sort=False)
    by_year = _group_stats(joined, ["year", "vol_regime"]).sort_values(["year", "vol_regime"])

    trades_2022 = joined[joined["year"] == 2022].copy()
    high_vol_2022 = trades_2022[trades_2022["vol_regime"] == "high_vol"]
    non_high_vol_2022 = trades_2022[trades_2022["vol_regime"] != "high_vol"]
    unstable_2022 = trades_2022[trades_2022["trend_regime"] == "unstable_mixed"]
    downtrend_2022 = trades_2022[trades_2022["trend_regime"] == "downtrend"]
    losses_2022 = trades_2022.loc[pd.to_numeric(trades_2022["net_return"], errors="coerce") < 0, "net_return"].abs().sum()
    high_vol_losses = high_vol_2022.loc[pd.to_numeric(high_vol_2022["net_return"], errors="coerce") < 0, "net_return"].abs().sum()
    unstable_losses = unstable_2022.loc[pd.to_numeric(unstable_2022["net_return"], errors="coerce") < 0, "net_return"].abs().sum()
    downtrend_losses = downtrend_2022.loc[pd.to_numeric(downtrend_2022["net_return"], errors="coerce") < 0, "net_return"].abs().sum()

    filter_tests = _filter_rows(joined)
    summary: dict[str, Any] = {
        "idea": "relative_strength_pullback",
        "benchmark": benchmark,
        "benchmark_available": True,
        "benchmark_path": str(benchmark_path),
        "feature_definitions": {
            "volatility": "20-day benchmark daily-return standard deviation, shifted by 1 day, then split into tertiles",
            "trend": "shifted 20-day and 60-day benchmark returns classified into strong_uptrend, weak_uptrend, downtrend, unstable_mixed",
        },
        "skipped_count": int(len(skipped)),
        "filter_tests": filter_tests,
        "year_2022": {
            "baseline_profit_factor": _profit_factor(trades_2022["net_return"]),
            "high_vol_profit_factor": _profit_factor(high_vol_2022["net_return"]),
            "non_high_vol_profit_factor": _profit_factor(non_high_vol_2022["net_return"]),
            "unstable_mixed_profit_factor": _profit_factor(unstable_2022["net_return"]),
            "downtrend_profit_factor": _profit_factor(downtrend_2022["net_return"]),
            "baseline_trade_count": int(len(trades_2022)),
            "high_vol_trade_count": int(len(high_vol_2022)),
            "non_high_vol_trade_count": int(len(non_high_vol_2022)),
            "unstable_mixed_trade_count": int(len(unstable_2022)),
            "downtrend_trade_count": int(len(downtrend_2022)),
            "high_vol_loss_share": float(high_vol_losses / losses_2022) if losses_2022 else None,
            "unstable_mixed_loss_share": float(unstable_losses / losses_2022) if losses_2022 else None,
            "downtrend_loss_share": float(downtrend_losses / losses_2022) if losses_2022 else None,
        },
    }
    verdict, reason = _verdict(summary)
    summary["verdict"] = verdict
    summary["verdict_reason"] = reason

    by_bucket.to_csv(out_dir / "vol_trend_by_bucket.csv", index=False)
    by_year.to_csv(out_dir / "vol_trend_by_year.csv", index=False)
    (out_dir / "vol_trend_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_report(out_dir / "vol_trend_report.md", by_bucket, by_year, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze benchmark vol/trend sensitivity for relative_strength_pullback.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="research_sandbox/results/relative_strength_pullback_vol_trend")
    parser.add_argument("--benchmark", default="SPY", choices=["SPY", "QQQ"])
    args = parser.parse_args()
    summary = run(data_dir=args.data_dir, output_dir=args.output_dir, benchmark=args.benchmark)
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

