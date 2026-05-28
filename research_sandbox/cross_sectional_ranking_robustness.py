from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.benchmark_metrics import compute_benchmark_relative_metrics
from research_sandbox.cross_sectional_ranking_v1 import build_features
from research_sandbox.data_loader import load_data_dir, load_ohlcv_csv
from research_sandbox.vol_trend_sensitivity import _find_benchmark_path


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


def _annualized_vol(returns: pd.Series) -> float | None:
    x = pd.to_numeric(returns, errors="coerce").dropna()
    if len(x) <= 1:
        return None
    return float(x.std(ddof=0) * math.sqrt(252))


def _sharpe(returns: pd.Series) -> float | None:
    x = pd.to_numeric(returns, errors="coerce").dropna()
    if len(x) <= 1:
        return None
    std = float(x.std(ddof=0))
    if std <= 0:
        return None
    return float((x.mean() / std) * math.sqrt(252))


def _max_drawdown(equity: pd.Series) -> float | None:
    x = pd.to_numeric(equity, errors="coerce").dropna()
    if x.empty:
        return None
    dd = x / x.cummax() - 1.0
    return float(dd.min())


def _cagr(equity: pd.DataFrame) -> float | None:
    if equity.empty or len(equity) < 2:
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


def _rank_daily(
    features: pd.DataFrame,
    top_n: int,
    weights: dict[str, float],
) -> pd.DataFrame:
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
        weights["relative_momentum_60"] * x["relative_momentum_60"]
        + weights["momentum_60"] * x["mom60"]
        + weights["momentum_20"] * x["mom20"]
        - weights["volatility_20"] * x["volatility_20"]
        + weights["distance_100dma"] * x["distance_100dma"]
        - weights["pullback_5_abs"] * x["pullback5"].abs()
    )
    x = x.sort_values(["date", "score", "ticker"], ascending=[True, False, True])
    x["rank"] = x.groupby("date")["score"].rank(method="first", ascending=False)
    selected = x[x["rank"] <= int(top_n)].copy()
    selected["weight"] = 1.0 / float(top_n)
    return selected[["date", "ticker", "score", "rank", "weight"]].reset_index(drop=True)


def _rebalance_due(signal_date: pd.Timestamp, mode: str) -> bool:
    if mode == "daily":
        return True
    if mode == "weekly":
        return signal_date.weekday() == 0
    if mode == "monthly":
        return signal_date.day <= 7 and signal_date.weekday() == 0
    raise ValueError(f"Unsupported rebalance mode: {mode}")


def _simulate(
    features: pd.DataFrame,
    universe: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    top_n: int,
    cost_bps: float,
    rebalance_mode: str,
    weights: dict[str, float],
) -> tuple[dict[str, Any], pd.DataFrame]:
    picks = _rank_daily(features, top_n=top_n, weights=weights)
    returns = universe[["date", "ticker", "close"]].copy().sort_values(["ticker", "date"])
    returns["asset_return"] = returns.groupby("ticker")["close"].pct_change()
    returns_lookup = {
        (pd.Timestamp(r["date"]), str(r["ticker"])): float(r["asset_return"])
        for _, r in returns.dropna(subset=["asset_return"]).iterrows()
    }
    dates = sorted(pd.to_datetime(universe["date"]).dropna().unique())
    picks_by_date = {pd.Timestamp(d): g.copy() for d, g in picks.groupby("date")}

    prev_weights: dict[str, float] = {}
    active_weights: dict[str, float] = {}
    eq = 1.0
    cost_rate = float(cost_bps) / 10_000.0
    rows = []
    for i in range(1, len(dates)):
        dt = pd.Timestamp(dates[i])
        signal_date = pd.Timestamp(dates[i - 1])
        if _rebalance_due(signal_date, rebalance_mode):
            target_df = picks_by_date.get(signal_date, pd.DataFrame(columns=["ticker", "weight"]))
            target_weights = {str(r["ticker"]): float(r["weight"]) for _, r in target_df.iterrows()}
        else:
            target_weights = active_weights.copy()
        turnover = sum(abs(target_weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in set(target_weights) | set(prev_weights))
        gross = sum(w * float(returns_lookup.get((dt, t), 0.0)) for t, w in target_weights.items())
        net = gross - (turnover * cost_rate)
        eq *= (1.0 + net)
        rows.append(
            {
                "date": dt.date().isoformat(),
                "signal_date": signal_date.date().isoformat(),
                "equity": eq,
                "gross_return": gross,
                "net_return": net,
                "turnover": turnover,
                "holdings": len(target_weights),
                "top_n": int(top_n),
                "cost_bps": float(cost_bps),
                "rebalance_mode": rebalance_mode,
            }
        )
        prev_weights = target_weights
        active_weights = target_weights

    equity = pd.DataFrame(rows)
    bench, _ = compute_benchmark_relative_metrics(
        portfolio_equity=equity[["date", "equity"]].copy(),
        benchmark_ohlcv=benchmark_df,
        benchmark_name="SPY",
    )
    ret = pd.to_numeric(equity["net_return"], errors="coerce").dropna()
    metrics = {
        "top_n": int(top_n),
        "cost_bps": float(cost_bps),
        "rebalance_mode": rebalance_mode,
        "cagr": _cagr(equity[["date", "equity"]].copy()),
        "excess_cagr": bench.get("excess_CAGR"),
        "sharpe": _sharpe(ret),
        "benchmark_sharpe": bench.get("benchmark_sharpe"),
        "max_drawdown": _max_drawdown(pd.to_numeric(equity["equity"], errors="coerce")),
        "turnover": float(pd.to_numeric(equity["turnover"], errors="coerce").mean()) if not equity.empty else None,
        "beta": bench.get("beta"),
        "correlation": bench.get("correlation"),
        "benchmark_cagr": bench.get("benchmark_CAGR"),
    }
    return metrics, equity


def _train_test_split_metrics(equity: pd.DataFrame, benchmark_df: pd.DataFrame) -> dict[str, Any]:
    if equity.empty:
        return {"train": {}, "test": {}, "train_fraction": 0.7}
    split = max(1, int(len(equity) * 0.7))
    train = equity.iloc[:split].copy()
    test = equity.iloc[split:].copy()

    def _block(df: pd.DataFrame) -> dict[str, Any]:
        if df.empty:
            return {"cagr": None, "excess_cagr": None, "sharpe": None}
        bench, _ = compute_benchmark_relative_metrics(df[["date", "equity"]].copy(), benchmark_df, benchmark_name="SPY")
        return {
            "cagr": _cagr(df[["date", "equity"]].copy()),
            "excess_cagr": bench.get("excess_CAGR"),
            "sharpe": _sharpe(pd.to_numeric(df["net_return"], errors="coerce").dropna()),
        }

    return {"train_fraction": 0.7, "train": _block(train), "test": _block(test)}


def run(
    data_dir: str | Path = "data/market_data/nasdaq100",
    benchmark: str = "SPY",
    output_dir: str | Path = "research_sandbox/results/cross_sectional_ranking_robustness",
) -> dict[str, Any]:
    root = Path(data_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    benchmark_path = _find_benchmark_path(root, benchmark)
    if benchmark_path is None:
        raise ValueError(f"Benchmark CSV not found for {benchmark}")
    benchmark_df = load_ohlcv_csv(benchmark_path)
    universe = load_data_dir(root)
    features = build_features(universe, benchmark_df)

    base_weights = {
        "relative_momentum_60": 0.35,
        "momentum_60": 0.25,
        "momentum_20": 0.15,
        "volatility_20": 0.10,
        "distance_100dma": 0.10,
        "pullback_5_abs": 0.05,
    }

    cost_rows = []
    topn_rows = []
    rebalance_rows = []
    ablation_rows = []
    yearly_rows = []

    # Cost sensitivity
    for c in [0, 5, 10, 20, 30, 50]:
        for n in [5, 10, 20]:
            m, _ = _simulate(features, universe, benchmark_df, top_n=n, cost_bps=float(c), rebalance_mode="daily", weights=base_weights)
            cost_rows.append(m)

    # Rebalance sensitivity (top_n=10)
    for mode in ["daily", "weekly", "monthly"]:
        m, _ = _simulate(features, universe, benchmark_df, top_n=10, cost_bps=10.0, rebalance_mode=mode, weights=base_weights)
        rebalance_rows.append(m)

    # Top-N sensitivity
    for n in [3, 5, 10, 15, 20, 30]:
        m, eq = _simulate(features, universe, benchmark_df, top_n=n, cost_bps=10.0, rebalance_mode="daily", weights=base_weights)
        topn_rows.append(m)
        if n == 10:
            # Yearly detailed for baseline top_n=10
            eq_tmp = eq.copy()
            eq_tmp["year"] = pd.to_datetime(eq_tmp["date"]).dt.year
            spy = benchmark_df[["date", "close"]].copy().rename(columns={"close": "spy_close"})
            spy["date"] = pd.to_datetime(spy["date"], errors="coerce")
            eq_tmp["date"] = pd.to_datetime(eq_tmp["date"], errors="coerce")
            merged = eq_tmp.merge(spy, on="date", how="left").dropna(subset=["spy_close"]).copy()
            merged["year"] = merged["date"].dt.year
            for year, g in merged.groupby("year"):
                pf = float(g.iloc[0]["equity"])
                pl = float(g.iloc[-1]["equity"])
                bf = float(g.iloc[0]["spy_close"])
                bl = float(g.iloc[-1]["spy_close"])
                yearly_rows.append(
                    {
                        "year": int(year),
                        "portfolio_return": (pl / pf - 1.0) if pf > 0 else None,
                        "spy_return": (bl / bf - 1.0) if bf > 0 else None,
                        "excess_return": ((pl / pf - 1.0) - (bl / bf - 1.0)) if pf > 0 and bf > 0 else None,
                        "portfolio_max_drawdown_year": _max_drawdown(pd.to_numeric(g["equity"], errors="coerce")),
                    }
                )
            train_test = _train_test_split_metrics(eq, benchmark_df)

    # Ablation
    ablations = {
        "base": base_weights,
        "without_relative_momentum_60": {**base_weights, "relative_momentum_60": 0.0},
        "without_volatility_penalty": {**base_weights, "volatility_20": 0.0},
        "without_pullback_penalty": {**base_weights, "pullback_5_abs": 0.0},
        "without_distance_100dma": {**base_weights, "distance_100dma": 0.0},
        "momentum_only": {
            "relative_momentum_60": 0.50,
            "momentum_60": 0.30,
            "momentum_20": 0.20,
            "volatility_20": 0.0,
            "distance_100dma": 0.0,
            "pullback_5_abs": 0.0,
        },
    }
    for name, weights in ablations.items():
        m, _ = _simulate(features, universe, benchmark_df, top_n=10, cost_bps=10.0, rebalance_mode="daily", weights=weights)
        m["ablation"] = name
        ablation_rows.append(m)

    cost_df = pd.DataFrame(cost_rows)
    rebalance_df = pd.DataFrame(rebalance_rows)
    topn_df = pd.DataFrame(topn_rows)
    yearly_df = pd.DataFrame(yearly_rows).sort_values("year").reset_index(drop=True)
    ablation_df = pd.DataFrame(ablation_rows)

    # Verdict heuristic
    cost_ok = cost_df[(cost_df["top_n"] == 10) & (cost_df["cost_bps"].isin([0.0, 5.0, 10.0, 20.0, 30.0]))]
    cost_pass = int(((cost_ok["excess_cagr"] > 0) & (cost_ok["sharpe"] >= cost_ok["benchmark_sharpe"])).sum())
    reb_pass = int(((rebalance_df["excess_cagr"] > 0) & (rebalance_df["sharpe"] >= rebalance_df["benchmark_sharpe"])).sum())
    topn_pass = int(((topn_df["excess_cagr"] > 0) & (topn_df["sharpe"] >= topn_df["benchmark_sharpe"])).sum())
    abl_pass = int(((ablation_df["excess_cagr"] > 0) & (ablation_df["sharpe"] >= ablation_df["benchmark_sharpe"])).sum())

    if cost_pass >= 4 and reb_pass >= 2 and topn_pass >= 3 and abl_pass >= 3:
        verdict = "ROBUST"
    elif cost_pass >= 2 and reb_pass >= 1 and topn_pass >= 2:
        verdict = "WEAK_BUT_PROMISING"
    elif topn_pass >= 1:
        verdict = "FRAGILE"
    else:
        verdict = "REJECT"

    summary = {
        "name": "cross_sectional_ranking_robustness",
        "data_dir": str(root),
        "benchmark": benchmark,
        "benchmark_path": str(benchmark_path),
        "base_formula_frozen": True,
        "assumption": "close_to_close_daily_returns_with_next_day_signal_shift",
        "cost_sensitivity_counts": {"pass_count": cost_pass},
        "rebalance_sensitivity_counts": {"pass_count": reb_pass},
        "topn_sensitivity_counts": {"pass_count": topn_pass},
        "ablation_counts": {"pass_count": abl_pass},
        "focused_years": {
            str(y): _json_safe(
                yearly_df[yearly_df["year"] == y].iloc[0].to_dict() if not yearly_df[yearly_df["year"] == y].empty else {}
            )
            for y in [2018, 2020, 2022, 2023]
        },
        "train_test_topn10": _json_safe(train_test),
        "final_verdict": verdict,
    }

    cost_df.to_csv(out / "cost_sensitivity.csv", index=False)
    topn_df.to_csv(out / "topn_sensitivity.csv", index=False)
    rebalance_df.to_csv(out / "rebalance_sensitivity.csv", index=False)
    yearly_df.to_csv(out / "yearly.csv", index=False)
    ablation_df.to_csv(out / "ablation.csv", index=False)
    (out / "robustness_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    report_lines = [
        "# Cross-Sectional Ranking Robustness",
        "",
        f"- final_verdict: **{verdict}**",
        "- base scoring formula kept fixed; only sensitivity/ablation analysis executed",
        "",
        "## Cost Sensitivity (excerpt)",
        "",
        cost_df[cost_df["top_n"].isin([5, 10, 20])].head(18).to_csv(index=False),
        "",
        "## Rebalance Sensitivity",
        "",
        rebalance_df.to_csv(index=False),
        "",
        "## Top-N Sensitivity",
        "",
        topn_df.to_csv(index=False),
        "",
        "## Yearly (focus includes 2018, 2020, 2022, 2023)",
        "",
        yearly_df.to_csv(index=False),
        "",
        "## Ablation",
        "",
        ablation_df.to_csv(index=False),
        "",
    ]
    (out / "robustness_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps(_json_safe(result), indent=2, allow_nan=False))
