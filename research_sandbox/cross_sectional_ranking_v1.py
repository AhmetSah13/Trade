from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.benchmark_metrics import compute_benchmark_relative_metrics
from research_sandbox.data_loader import load_data_dir, load_ohlcv_csv
from research_sandbox.vol_trend_sensitivity import _find_benchmark_path

TOP_N_OPTIONS = [5, 10, 20]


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


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min()) if not dd.empty else 0.0


def _annualized_vol(returns: pd.Series) -> float | None:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if len(r) <= 1:
        return None
    return float(r.std(ddof=0) * math.sqrt(252))


def _sharpe(returns: pd.Series) -> float | None:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if len(r) <= 1:
        return None
    std = float(r.std(ddof=0))
    if std <= 0:
        return None
    return float((r.mean() / std) * math.sqrt(252))


def _cagr(equity: pd.DataFrame) -> float | None:
    if equity.empty:
        return None
    start = pd.Timestamp(equity.iloc[0]["date"])
    end = pd.Timestamp(equity.iloc[-1]["date"])
    years = (end - start).days / 365.25
    if years <= 0:
        return None
    start_eq = float(equity.iloc[0]["equity"])
    end_eq = float(equity.iloc[-1]["equity"])
    if start_eq <= 0 or end_eq <= 0:
        return None
    return float((end_eq / start_eq) ** (1.0 / years) - 1.0)


def _yearly_returns(equity: pd.DataFrame) -> pd.DataFrame:
    if equity.empty:
        return pd.DataFrame(columns=["year", "return"])
    out = []
    tmp = equity.copy()
    tmp["year"] = pd.to_datetime(tmp["date"]).dt.year
    for year, group in tmp.groupby("year"):
        first = float(group.iloc[0]["equity"])
        last = float(group.iloc[-1]["equity"])
        out.append({"year": int(year), "return": (last / first - 1.0) if first > 0 else None})
    return pd.DataFrame(out)


def _train_test_metrics(equity: pd.DataFrame, train_fraction: float = 0.7) -> dict[str, Any]:
    if equity.empty:
        return {"train": {}, "test": {}, "train_fraction": train_fraction}
    split_idx = max(1, int(len(equity) * train_fraction))
    train = equity.iloc[:split_idx].copy()
    test = equity.iloc[split_idx:].copy() if split_idx < len(equity) else equity.iloc[0:0].copy()

    def _block_metrics(df: pd.DataFrame) -> dict[str, Any]:
        if df.empty:
            return {"total_return": None, "cagr": None, "sharpe": None, "max_drawdown": None}
        rets = pd.to_numeric(df["net_return"], errors="coerce").dropna()
        return {
            "total_return": float(df.iloc[-1]["equity"] / df.iloc[0]["equity"] - 1.0) if len(df) > 1 else 0.0,
            "cagr": _cagr(df),
            "sharpe": _sharpe(rets),
            "max_drawdown": _max_drawdown(pd.to_numeric(df["equity"], errors="coerce")),
        }

    return {"train_fraction": train_fraction, "train": _block_metrics(train), "test": _block_metrics(test)}


def build_features(universe: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    spy = benchmark[["date", "close"]].copy().rename(columns={"close": "spy_close"})
    spy = spy.sort_values("date")
    spy["spy_mom60"] = spy["spy_close"] / spy["spy_close"].shift(60) - 1.0

    df = universe.copy().sort_values(["ticker", "date"])
    df["mom60"] = df.groupby("ticker")["close"].transform(lambda s: s / s.shift(60) - 1.0)
    df["mom20"] = df.groupby("ticker")["close"].transform(lambda s: s / s.shift(20) - 1.0)
    df["pullback5"] = df.groupby("ticker")["close"].transform(lambda s: s / s.shift(5) - 1.0)
    df["ma100"] = df.groupby("ticker")["close"].transform(lambda s: s.rolling(100, min_periods=100).mean())
    df["distance_100dma"] = df["close"] / df["ma100"] - 1.0
    df["ret1"] = df.groupby("ticker")["close"].pct_change()
    df["volatility_20"] = df.groupby("ticker")["ret1"].transform(lambda s: s.rolling(20, min_periods=20).std(ddof=0))
    # No-lookahead for liquidity denominator
    df["avg_vol20_shifted"] = df.groupby("ticker")["volume"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1)
    )
    df["liquidity_ok"] = (df["close"] >= 5.0) & (df["avg_vol20_shifted"] >= 100_000.0)

    df = df.merge(spy[["date", "spy_mom60"]], on="date", how="left")
    df["relative_momentum_60"] = df["mom60"] - df["spy_mom60"]
    return df


def _rank_daily(features: pd.DataFrame, top_n: int) -> pd.DataFrame:
    cols = [
        "ticker",
        "date",
        "relative_momentum_60",
        "mom60",
        "mom20",
        "volatility_20",
        "distance_100dma",
        "pullback5",
        "liquidity_ok",
    ]
    x = features[cols].copy()
    x = x[x["liquidity_ok"]].copy()
    x = x.dropna(
        subset=[
            "relative_momentum_60",
            "mom60",
            "mom20",
            "volatility_20",
            "distance_100dma",
            "pullback5",
        ]
    )
    x["score"] = (
        0.35 * x["relative_momentum_60"]
        + 0.25 * x["mom60"]
        + 0.15 * x["mom20"]
        - 0.10 * x["volatility_20"]
        + 0.10 * x["distance_100dma"]
        - 0.05 * x["pullback5"].abs()
    )
    x = x.sort_values(["date", "score", "ticker"], ascending=[True, False, True])
    x["rank"] = x.groupby("date")["score"].rank(method="first", ascending=False)
    selected = x[x["rank"] <= int(top_n)].copy()
    selected["weight"] = 1.0 / float(top_n)
    return selected[["date", "ticker", "score", "rank", "weight"]].reset_index(drop=True)


def _build_daily_returns(universe: pd.DataFrame) -> pd.DataFrame:
    out = universe[["date", "ticker", "close"]].copy().sort_values(["ticker", "date"])
    out["asset_return"] = out.groupby("ticker")["close"].pct_change()
    return out


def run_one_topn(
    features: pd.DataFrame,
    universe: pd.DataFrame,
    benchmark: pd.DataFrame,
    top_n: int,
    cost_bps: float,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    picks = _rank_daily(features, top_n=top_n)
    daily_rets = _build_daily_returns(universe)
    dates = sorted(pd.to_datetime(universe["date"]).dropna().unique())
    if len(dates) < 2:
        empty = pd.DataFrame(columns=["top_n", "date", "equity", "net_return", "gross_return", "turnover", "holdings_count"])
        return {"top_n": top_n}, empty, pd.DataFrame(), pd.DataFrame()

    picks_by_date = {pd.Timestamp(d): g.copy() for d, g in picks.groupby("date")}
    prev_weights: dict[str, float] = {}
    rows = []
    holdings_rows = []
    equity = 1.0
    cost_rate = float(cost_bps) / 10_000.0

    returns_lookup = {
        (pd.Timestamp(r["date"]), str(r["ticker"])): float(r["asset_return"])
        for _, r in daily_rets.dropna(subset=["asset_return"]).iterrows()
    }

    for i in range(1, len(dates)):
        dt = pd.Timestamp(dates[i])
        signal_date = pd.Timestamp(dates[i - 1])
        target = picks_by_date.get(signal_date, pd.DataFrame(columns=["ticker", "weight"]))
        curr_weights = {str(r["ticker"]): float(r["weight"]) for _, r in target.iterrows()}

        turnover = sum(abs(curr_weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in set(curr_weights) | set(prev_weights))
        gross_return = 0.0
        for ticker, w in curr_weights.items():
            gross_return += w * float(returns_lookup.get((dt, ticker), 0.0))
        net_return = gross_return - (turnover * cost_rate)
        equity *= (1.0 + net_return)
        rows.append(
            {
                "top_n": int(top_n),
                "date": dt.date().isoformat(),
                "signal_date": signal_date.date().isoformat(),
                "equity": equity,
                "gross_return": gross_return,
                "net_return": net_return,
                "turnover": turnover,
                "holdings_count": int(len(curr_weights)),
            }
        )
        for ticker, w in curr_weights.items():
            holdings_rows.append(
                {
                    "top_n": int(top_n),
                    "date": dt.date().isoformat(),
                    "signal_date": signal_date.date().isoformat(),
                    "ticker": ticker,
                    "weight": w,
                }
            )
        prev_weights = curr_weights

    equity_df = pd.DataFrame(rows)
    holdings_df = pd.DataFrame(holdings_rows)
    yearly_df = _yearly_returns(equity_df[["date", "equity"]].copy())
    yearly_df["top_n"] = int(top_n)

    bench_metrics, _ = compute_benchmark_relative_metrics(
        portfolio_equity=equity_df[["date", "equity"]].copy(),
        benchmark_ohlcv=benchmark,
        benchmark_name="SPY",
    )
    rets = pd.to_numeric(equity_df["net_return"], errors="coerce").dropna()
    metrics = {
        "top_n": int(top_n),
        "assumption": "close_to_close_daily_returns_with_next_day_signal_shift",
        "total_return": float(equity_df.iloc[-1]["equity"] - 1.0) if not equity_df.empty else None,
        "cagr": _cagr(equity_df[["date", "equity"]].copy()),
        "max_drawdown": _max_drawdown(pd.to_numeric(equity_df["equity"], errors="coerce")) if not equity_df.empty else None,
        "annualized_volatility": _annualized_vol(rets),
        "sharpe": _sharpe(rets),
        "turnover_avg": float(pd.to_numeric(equity_df["turnover"], errors="coerce").mean()) if not equity_df.empty else None,
        "average_holdings": float(pd.to_numeric(equity_df["holdings_count"], errors="coerce").mean()) if not equity_df.empty else None,
        "benchmark_cagr": bench_metrics.get("benchmark_CAGR"),
        "excess_cagr": bench_metrics.get("excess_CAGR"),
        "benchmark_sharpe": bench_metrics.get("benchmark_sharpe"),
        "beta": bench_metrics.get("beta"),
        "correlation": bench_metrics.get("correlation"),
        "portfolio_sharpe_vs_benchmark": {
            "portfolio_sharpe": bench_metrics.get("portfolio_sharpe"),
            "benchmark_sharpe": bench_metrics.get("benchmark_sharpe"),
        },
        "train_test": _train_test_metrics(equity_df),
    }
    return metrics, equity_df, holdings_df, yearly_df


def _table_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def _final_verdict(simulations: list[dict[str, Any]]) -> str:
    if not simulations:
        return "INCONCLUSIVE"
    valid = [
        s
        for s in simulations
        if isinstance(s.get("excess_cagr"), (int, float))
        and isinstance((s.get("portfolio_sharpe_vs_benchmark") or {}).get("portfolio_sharpe"), (int, float))
        and isinstance((s.get("portfolio_sharpe_vs_benchmark") or {}).get("benchmark_sharpe"), (int, float))
    ]
    if not valid:
        return "INCONCLUSIVE"
    if any(
        s["excess_cagr"] > 0
        and (s["portfolio_sharpe_vs_benchmark"]["portfolio_sharpe"] >= s["portfolio_sharpe_vs_benchmark"]["benchmark_sharpe"])
        for s in valid
    ):
        return "PASS_BENCHMARK_GATE"
    return "FAIL_BENCHMARK_GATE"


def run(
    data_dir: str | Path,
    benchmark: str = "SPY",
    cost_bps: float = 10.0,
    output_dir: str | Path = "research_sandbox/results/cross_sectional_ranking_v1",
) -> dict[str, Any]:
    root = Path(data_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    universe = load_data_dir(root)
    benchmark_path = _find_benchmark_path(root, benchmark)
    if benchmark_path is None:
        raise ValueError(f"Benchmark CSV not found for {benchmark}")
    benchmark_df = load_ohlcv_csv(benchmark_path)
    features = build_features(universe, benchmark_df)

    all_metrics = []
    all_equity = []
    all_holdings = []
    all_yearly = []
    for top_n in TOP_N_OPTIONS:
        metrics, equity_df, holdings_df, yearly_df = run_one_topn(
            features=features,
            universe=universe,
            benchmark=benchmark_df,
            top_n=top_n,
            cost_bps=cost_bps,
        )
        all_metrics.append(metrics)
        all_equity.append(equity_df)
        all_holdings.append(holdings_df)
        all_yearly.append(yearly_df)

    equity_all = pd.concat(all_equity, ignore_index=True) if all_equity else pd.DataFrame()
    holdings_all = pd.concat(all_holdings, ignore_index=True) if all_holdings else pd.DataFrame()
    yearly_all = pd.concat(all_yearly, ignore_index=True) if all_yearly else pd.DataFrame()
    verdict = _final_verdict(all_metrics)

    summary = {
        "name": "cross_sectional_ranking_v1",
        "data_dir": str(root),
        "benchmark": benchmark,
        "benchmark_path": str(benchmark_path),
        "cost_bps": float(cost_bps),
        "assumption": "close_to_close_daily_returns_with_next_day_signal_shift",
        "simulations": all_metrics,
        "final_verdict": verdict,
    }

    (out / "cross_sectional_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    equity_all.to_csv(out / "cross_sectional_equity.csv", index=False)
    holdings_all.to_csv(out / "cross_sectional_holdings.csv", index=False)
    yearly_all.to_csv(out / "cross_sectional_yearly.csv", index=False)

    report_rows = pd.DataFrame(
        [
            {
                "top_n": s["top_n"],
                "cagr": s.get("cagr"),
                "benchmark_cagr": s.get("benchmark_cagr"),
                "excess_cagr": s.get("excess_cagr"),
                "sharpe": s.get("sharpe"),
                "benchmark_sharpe": (s.get("portfolio_sharpe_vs_benchmark") or {}).get("benchmark_sharpe"),
                "max_drawdown": s.get("max_drawdown"),
                "beta": s.get("beta"),
                "correlation": s.get("correlation"),
                "turnover_avg": s.get("turnover_avg"),
            }
            for s in all_metrics
        ]
    )
    report = [
        "# Cross-Sectional Ranking v1",
        "",
        "- sandbox-only research output",
        "- assumption: close-to-close return modeling with next-day signal shift (not executable next-open simulator)",
        f"- final_verdict: **{verdict}**",
        "",
        "## Top-N Results",
        "",
        _table_md(report_rows),
        "",
    ]
    (out / "cross_sectional_report.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sandbox cross-sectional ranking v1.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--benchmark", default="SPY", choices=["SPY", "QQQ"])
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--output-dir", default="research_sandbox/results/cross_sectional_ranking_v1")
    args = parser.parse_args()
    result = run(
        data_dir=args.data_dir,
        benchmark=args.benchmark,
        cost_bps=args.cost_bps,
        output_dir=args.output_dir,
    )
    print(json.dumps(_json_safe(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
