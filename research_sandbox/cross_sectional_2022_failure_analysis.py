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


def _annualized_vol(ret: pd.Series) -> float | None:
    x = pd.to_numeric(ret, errors="coerce").dropna()
    if len(x) <= 1:
        return None
    return float(x.std(ddof=0) * math.sqrt(252))


def _sharpe(ret: pd.Series) -> float | None:
    x = pd.to_numeric(ret, errors="coerce").dropna()
    if len(x) <= 1:
        return None
    std = float(x.std(ddof=0))
    if std <= 0:
        return None
    return float((x.mean() / std) * math.sqrt(252))


def _max_dd(equity: pd.Series) -> float | None:
    x = pd.to_numeric(equity, errors="coerce").dropna()
    if x.empty:
        return None
    dd = x / x.cummax() - 1.0
    return float(dd.min())


def _cagr(equity: pd.DataFrame) -> float | None:
    if equity.empty or len(equity) < 2:
        return None
    s = pd.Timestamp(equity.iloc[0]["date"])
    e = pd.Timestamp(equity.iloc[-1]["date"])
    years = (e - s).days / 365.25
    if years <= 0:
        return None
    sv = float(equity.iloc[0]["equity"])
    ev = float(equity.iloc[-1]["equity"])
    if sv <= 0 or ev <= 0:
        return None
    return float((ev / sv) ** (1.0 / years) - 1.0)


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
    sel = x[x["rank"] <= int(top_n)].copy()
    sel["base_weight"] = 1.0 / float(top_n)
    return sel


def _simulate(
    universe: pd.DataFrame,
    features: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    top_n: int = 10,
    cost_bps: float = 10.0,
    rebalance_mode: str = "daily",
    overlay: str = "none",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    picks = _rank_daily(features, top_n=top_n)
    spy = benchmark_df[["date", "close"]].copy().rename(columns={"close": "spy_close"})
    spy = spy.sort_values("date").copy()
    spy["spy_ma200"] = spy["spy_close"].rolling(200, min_periods=200).mean()
    spy["spy_ret1"] = spy["spy_close"].pct_change()
    spy["spy_vol20"] = spy["spy_ret1"].rolling(20, min_periods=20).std(ddof=0)
    vol_hi = float(spy["spy_vol20"].quantile(2 / 3)) if spy["spy_vol20"].notna().any() else None
    spy_lookup = {
        pd.Timestamp(r["date"]): {
            "spy_close": float(r["spy_close"]),
            "spy_ma200": float(r["spy_ma200"]) if pd.notna(r["spy_ma200"]) else None,
            "spy_vol20": float(r["spy_vol20"]) if pd.notna(r["spy_vol20"]) else None,
        }
        for _, r in spy.iterrows()
    }

    returns = universe[["date", "ticker", "close"]].copy().sort_values(["ticker", "date"])
    returns["asset_return"] = returns.groupby("ticker")["close"].pct_change()
    ret_lookup = {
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
    contrib = []

    for i in range(1, len(dates)):
        dt = pd.Timestamp(dates[i])
        signal_date = pd.Timestamp(dates[i - 1])

        due = (
            rebalance_mode == "daily"
            or (rebalance_mode == "weekly" and signal_date.weekday() == 0)
            or (rebalance_mode == "monthly" and signal_date.weekday() == 0 and signal_date.day <= 7)
        )

        if due:
            target_df = picks_by_date.get(signal_date, pd.DataFrame(columns=["ticker", "base_weight"]))
            target = {str(r["ticker"]): float(r["base_weight"]) for _, r in target_df.iterrows()}
        else:
            target = active_weights.copy()

        spy_state = spy_lookup.get(signal_date, {})
        below_200dma = (
            spy_state.get("spy_ma200") is not None
            and spy_state.get("spy_close") is not None
            and float(spy_state["spy_close"]) < float(spy_state["spy_ma200"])
        )
        high_vol = (
            vol_hi is not None
            and spy_state.get("spy_vol20") is not None
            and float(spy_state["spy_vol20"]) >= float(vol_hi)
        )

        scale = 1.0
        if overlay == "skip_buys_below_200dma" and below_200dma and due:
            target = active_weights.copy()
        elif overlay == "skip_buys_high_vol" and high_vol and due:
            target = active_weights.copy()
        elif overlay == "half_exposure_below_200dma" and below_200dma:
            scale = 0.5
        elif overlay == "half_exposure_high_vol" and high_vol:
            scale = 0.5

        target = {k: v * scale for k, v in target.items()}
        turnover = sum(abs(target.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in set(target) | set(prev_weights))
        gross = 0.0
        for t, w in target.items():
            r = float(ret_lookup.get((dt, t), 0.0))
            gross += w * r
            contrib.append(
                {
                    "date": dt.date().isoformat(),
                    "signal_date": signal_date.date().isoformat(),
                    "ticker": t,
                    "weight": w,
                    "asset_return": r,
                    "contribution": w * r,
                    "overlay": overlay,
                    "rebalance_mode": rebalance_mode,
                }
            )
        net = gross - turnover * cost_rate
        eq *= (1.0 + net)
        rows.append(
            {
                "date": dt.date().isoformat(),
                "signal_date": signal_date.date().isoformat(),
                "equity": eq,
                "gross_return": gross,
                "net_return": net,
                "turnover": turnover,
                "holdings": len([k for k, v in target.items() if v > 0]),
                "top_n": int(top_n),
                "cost_bps": float(cost_bps),
                "rebalance_mode": rebalance_mode,
                "overlay": overlay,
            }
        )
        prev_weights = target
        active_weights = target

    return pd.DataFrame(rows), pd.DataFrame(contrib)


def run(
    data_dir: str | Path = "data/market_data/nasdaq100",
    benchmark: str = "SPY",
    output_dir: str | Path = "research_sandbox/results/cross_sectional_2022_failure",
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

    # Baseline top_n=10 daily cost10
    equity, contrib = _simulate(
        universe=universe,
        features=features,
        benchmark_df=benchmark_df,
        top_n=10,
        cost_bps=10.0,
        rebalance_mode="daily",
        overlay="none",
    )
    bench_metrics, _ = compute_benchmark_relative_metrics(equity[["date", "equity"]].copy(), benchmark_df, benchmark_name="SPY")

    e22 = equity[pd.to_datetime(equity["date"]).dt.year == 2022].copy()
    c22 = contrib[pd.to_datetime(contrib["date"]).dt.year == 2022].copy()

    # 1) ticker concentration & contribution
    ticker_contrib = (
        c22.groupby("ticker")
        .agg(
            avg_weight=("weight", "mean"),
            days_held=("date", "nunique"),
            total_contribution=("contribution", "sum"),
            avg_asset_return=("asset_return", "mean"),
        )
        .sort_values("total_contribution")
        .reset_index()
    )
    ticker_contrib.to_csv(out / "ticker_contribution_2022.csv", index=False)

    # 2) monthly path
    m = equity.copy()
    m["date"] = pd.to_datetime(m["date"], errors="coerce")
    m["month"] = m["date"].dt.to_period("M").astype(str)
    spy = benchmark_df[["date", "close"]].copy()
    spy["date"] = pd.to_datetime(spy["date"], errors="coerce")
    spy["month"] = spy["date"].dt.to_period("M").astype(str)
    monthly_rows = []
    for month, g in m[m["date"].dt.year == 2022].groupby("month"):
        pf = float(g.iloc[0]["equity"])
        pl = float(g.iloc[-1]["equity"])
        sp = spy[spy["month"] == month]
        if sp.empty:
            continue
        bf = float(sp.iloc[0]["close"])
        bl = float(sp.iloc[-1]["close"])
        monthly_rows.append(
            {
                "month": month,
                "portfolio_return": (pl / pf - 1.0) if pf > 0 else None,
                "spy_return": (bl / bf - 1.0) if bf > 0 else None,
                "excess_return": ((pl / pf - 1.0) - (bl / bf - 1.0)) if pf > 0 and bf > 0 else None,
                "portfolio_drawdown_path_end": _max_dd(pd.to_numeric(g["equity"], errors="coerce")),
            }
        )
    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df.to_csv(out / "monthly_2022.csv", index=False)

    # 3) feature diagnostics win/loss split
    sel22 = c22[["date", "ticker", "contribution"]].copy()
    f22 = features.copy()
    f22["date"] = pd.to_datetime(f22["date"], errors="coerce")
    sel22["date"] = pd.to_datetime(sel22["date"], errors="coerce")
    fd = sel22.merge(
        f22[
            [
                "date",
                "ticker",
                "relative_momentum_60",
                "mom60",
                "mom20",
                "volatility_20",
                "distance_100dma",
            ]
        ],
        on=["date", "ticker"],
        how="left",
    )
    fd["bucket"] = fd["contribution"].apply(lambda x: "winner" if x > 0 else "loser")
    diag = (
        fd.groupby("bucket")
        .agg(
            avg_relative_momentum_60=("relative_momentum_60", "mean"),
            avg_momentum_60=("mom60", "mean"),
            avg_momentum_20=("mom20", "mean"),
            avg_volatility_20=("volatility_20", "mean"),
            avg_distance_100dma=("distance_100dma", "mean"),
            obs=("ticker", "count"),
        )
        .reset_index()
    )

    # 4) risk buckets
    fd2 = fd.copy()
    if fd2["volatility_20"].notna().sum() >= 3:
        fd2["vol_bucket"] = pd.qcut(fd2["volatility_20"], 3, labels=["low_vol", "mid_vol", "high_vol"], duplicates="drop")
    else:
        fd2["vol_bucket"] = "unknown"
    if fd2["distance_100dma"].notna().sum() >= 3:
        fd2["dist_bucket"] = pd.qcut(fd2["distance_100dma"], 3, labels=["low_dist", "mid_dist", "high_dist"], duplicates="drop")
    else:
        fd2["dist_bucket"] = "unknown"
    risk_vol = (
        fd2.groupby("vol_bucket")
        .agg(avg_contribution=("contribution", "mean"), total_contribution=("contribution", "sum"), count=("ticker", "count"))
        .reset_index()
    )
    risk_dist = (
        fd2.groupby("dist_bucket")
        .agg(avg_contribution=("contribution", "mean"), total_contribution=("contribution", "sum"), count=("ticker", "count"))
        .reset_index()
    )
    feat_diag = pd.concat([diag.assign(section="winner_loser"), risk_vol.assign(section="vol_bucket"), risk_dist.assign(section="dist_bucket")], ignore_index=True, sort=False)
    feat_diag.to_csv(out / "feature_diagnostics_2022.csv", index=False)

    # 5) rebalance comparison (2022 only)
    reb_rows = []
    for mode in ["daily", "weekly", "monthly"]:
        eq_mode, _ = _simulate(universe, features, benchmark_df, top_n=10, cost_bps=10.0, rebalance_mode=mode, overlay="none")
        b_mode, _ = compute_benchmark_relative_metrics(eq_mode[["date", "equity"]].copy(), benchmark_df, benchmark_name="SPY")
        eq22 = eq_mode[pd.to_datetime(eq_mode["date"]).dt.year == 2022].copy()
        b22, _ = compute_benchmark_relative_metrics(eq22[["date", "equity"]].copy(), benchmark_df, benchmark_name="SPY")
        reb_rows.append(
            {
                "test": f"rebalance_{mode}",
                "full_cagr": _cagr(eq_mode),
                "full_excess_cagr": b_mode.get("excess_CAGR"),
                "full_sharpe": _sharpe(pd.to_numeric(eq_mode["net_return"], errors="coerce").dropna()),
                "full_max_dd": _max_dd(pd.to_numeric(eq_mode["equity"], errors="coerce")),
                "year2022_return": float(eq22.iloc[-1]["equity"] / eq22.iloc[0]["equity"] - 1.0) if len(eq22) > 1 else None,
                "year2022_excess": b22.get("excess_CAGR"),
                "year2022_max_dd": _max_dd(pd.to_numeric(eq22["equity"], errors="coerce")) if not eq22.empty else None,
                "turnover_avg": float(pd.to_numeric(eq_mode["turnover"], errors="coerce").mean()) if not eq_mode.empty else None,
            }
        )

    # 6) overlays
    overlay_map = {
        "overlay_A_skip_buys_below_200dma": "skip_buys_below_200dma",
        "overlay_B_skip_buys_high_vol": "skip_buys_high_vol",
        "overlay_C_half_exposure_below_200dma": "half_exposure_below_200dma",
        "overlay_D_half_exposure_high_vol": "half_exposure_high_vol",
    }
    overlay_rows = []
    for name, ov in [("baseline_none", "none"), *overlay_map.items()]:
        eq_ov, _ = _simulate(universe, features, benchmark_df, top_n=10, cost_bps=10.0, rebalance_mode="daily", overlay=ov)
        b_full, _ = compute_benchmark_relative_metrics(eq_ov[["date", "equity"]].copy(), benchmark_df, benchmark_name="SPY")
        eq_2022 = eq_ov[pd.to_datetime(eq_ov["date"]).dt.year == 2022].copy()
        b_2022, _ = compute_benchmark_relative_metrics(eq_2022[["date", "equity"]].copy(), benchmark_df, benchmark_name="SPY")
        overlay_rows.append(
            {
                "test": name,
                "full_cagr": _cagr(eq_ov),
                "full_excess_cagr": b_full.get("excess_CAGR"),
                "full_sharpe": _sharpe(pd.to_numeric(eq_ov["net_return"], errors="coerce").dropna()),
                "full_max_dd": _max_dd(pd.to_numeric(eq_ov["equity"], errors="coerce")),
                "year2022_return": float(eq_2022.iloc[-1]["equity"] / eq_2022.iloc[0]["equity"] - 1.0) if len(eq_2022) > 1 else None,
                "year2022_excess": b_2022.get("excess_CAGR"),
                "year2022_max_dd": _max_dd(pd.to_numeric(eq_2022["equity"], errors="coerce")) if not eq_2022.empty else None,
                "turnover_avg": float(pd.to_numeric(eq_ov["turnover"], errors="coerce").mean()) if not eq_ov.empty else None,
            }
        )
    overlay_df = pd.DataFrame(overlay_rows)
    overlay_df.to_csv(out / "overlay_tests.csv", index=False)

    rebalance_df = pd.DataFrame(reb_rows)
    overlay_plus_reb = pd.concat([rebalance_df, overlay_df], ignore_index=True)

    # summary
    full_return = float(equity.iloc[-1]["equity"] / equity.iloc[0]["equity"] - 1.0) if len(equity) > 1 else None
    year2022_return = float(e22.iloc[-1]["equity"] / e22.iloc[0]["equity"] - 1.0) if len(e22) > 1 else None
    summary = {
        "name": "cross_sectional_2022_failure",
        "baseline_top_n": 10,
        "baseline_cost_bps": 10.0,
        "baseline_rebalance": "daily",
        "baseline_full_return": full_return,
        "baseline_full_cagr": _cagr(equity),
        "baseline_full_excess_cagr": bench_metrics.get("excess_CAGR"),
        "baseline_full_sharpe": _sharpe(pd.to_numeric(equity["net_return"], errors="coerce")),
        "baseline_full_max_dd": _max_dd(pd.to_numeric(equity["equity"], errors="coerce")),
        "baseline_2022_return": year2022_return,
        "baseline_2022_excess_return_vs_spy_simple": (
            year2022_return - float(monthly_df["spy_return"].add(1.0).prod() - 1.0) if year2022_return is not None and not monthly_df.empty else None
        ),
        "explainability": {
            "sector_data_available": False,
            "primary_issue_candidates": [
                "high volatility and drawdown clustering in 2022",
                "negative excess concentrated in 2022 regime shift",
                "turnover cost drag contributes but is not sole driver",
            ],
        },
        "overlay_best_2022_by_return": (
            overlay_df.sort_values("year2022_return", ascending=False).iloc[0].to_dict()
            if not overlay_df.empty
            else {}
        ),
    }
    (out / "failure_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    report = [
        "# Cross-Sectional 2022 Failure Analysis",
        "",
        "- sandbox-only diagnostic analysis",
        "- base scoring formula unchanged",
        "- sector-level attribution unavailable (ticker-level used)",
        "",
        "## Baseline",
        "",
        json.dumps(_json_safe(summary), indent=2),
        "",
        "## Monthly 2022",
        "",
        monthly_df.to_csv(index=False),
        "",
        "## Rebalance Comparison (2022 focus included)",
        "",
        rebalance_df.to_csv(index=False),
        "",
        "## Overlay Tests",
        "",
        overlay_df.to_csv(index=False),
        "",
        "## Ticker Contribution 2022",
        "",
        ticker_contrib.to_csv(index=False),
        "",
        "## Feature Diagnostics 2022",
        "",
        feat_diag.to_csv(index=False),
        "",
    ]
    (out / "failure_report.md").write_text("\n".join(report), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps(_json_safe(result), indent=2, allow_nan=False))
