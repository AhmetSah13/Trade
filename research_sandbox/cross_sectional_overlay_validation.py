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


def _sharpe(returns: pd.Series) -> float | None:
    x = pd.to_numeric(returns, errors="coerce").dropna()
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


def _rebalance_due(signal_date: pd.Timestamp, mode: str) -> bool:
    if mode == "daily":
        return True
    if mode == "weekly":
        return signal_date.weekday() == 0
    if mode == "monthly":
        return signal_date.day <= 7 and signal_date.weekday() == 0
    raise ValueError(f"Unsupported rebalance mode: {mode}")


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
    return selected[["date", "ticker", "weight"]].reset_index(drop=True)


def _spy_regime(benchmark_df: pd.DataFrame) -> tuple[dict[pd.Timestamp, bool], float | None]:
    spy = benchmark_df[["date", "close"]].copy().sort_values("date")
    spy["spy_ret1"] = spy["close"].pct_change()
    # Volatilite sinyal günü kapanışına kadar hesaplanır; bir sonraki gün açılışında karar için kullanılır.
    spy["spy_vol20"] = spy["spy_ret1"].rolling(20, min_periods=20).std(ddof=0)
    vol_threshold = float(spy["spy_vol20"].quantile(2 / 3)) if spy["spy_vol20"].notna().any() else None
    high_vol_map = {}
    for _, r in spy.iterrows():
        dt = pd.Timestamp(r["date"])
        if vol_threshold is None or pd.isna(r["spy_vol20"]):
            high_vol_map[dt] = False
        else:
            high_vol_map[dt] = bool(float(r["spy_vol20"]) >= vol_threshold)
    return high_vol_map, vol_threshold


def _simulate(
    features: pd.DataFrame,
    universe: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    top_n: int,
    cost_bps: float,
    rebalance_mode: str,
    use_overlay: bool,
) -> pd.DataFrame:
    picks = _rank_daily(features, top_n=top_n)
    picks_by_date = {pd.Timestamp(d): g.copy() for d, g in picks.groupby("date")}
    high_vol_map, _ = _spy_regime(benchmark_df)

    returns = universe[["date", "ticker", "close"]].copy().sort_values(["ticker", "date"])
    returns["asset_return"] = returns.groupby("ticker")["close"].pct_change()
    ret_lookup = {
        (pd.Timestamp(r["date"]), str(r["ticker"])): float(r["asset_return"])
        for _, r in returns.dropna(subset=["asset_return"]).iterrows()
    }
    dates = sorted(pd.to_datetime(universe["date"]).dropna().unique())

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
            target = {str(r["ticker"]): float(r["weight"]) for _, r in target_df.iterrows()}
        else:
            target = active_weights.copy()

        high_vol = bool(high_vol_map.get(signal_date, False))
        if use_overlay and high_vol and _rebalance_due(signal_date, rebalance_mode):
            # Overlay: yüksek vol günlerinde yeni alım yapılmaz; mevcut portföy korunur.
            target = active_weights.copy()

        turnover = sum(abs(target.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in set(target) | set(prev_weights))
        gross = sum(w * float(ret_lookup.get((dt, t), 0.0)) for t, w in target.items())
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
                "holdings": len(target),
                "overlay_active": high_vol,
            }
        )
        prev_weights = target
        active_weights = target

    return pd.DataFrame(rows)


def _year_return(equity: pd.DataFrame, year: int) -> float | None:
    x = equity[pd.to_datetime(equity["date"]).dt.year == int(year)].copy()
    if len(x) <= 1:
        return None
    return float(x.iloc[-1]["equity"] / x.iloc[0]["equity"] - 1.0)


def _metrics(equity: pd.DataFrame, benchmark_df: pd.DataFrame) -> dict[str, Any]:
    bench, _ = compute_benchmark_relative_metrics(equity[["date", "equity"]].copy(), benchmark_df, benchmark_name="SPY")
    y22 = _year_return(equity, 2022)

    spy = benchmark_df[["date", "close"]].copy()
    spy["date"] = pd.to_datetime(spy["date"], errors="coerce")
    s22 = spy[spy["date"].dt.year == 2022].copy()
    spy22 = None
    if len(s22) > 1:
        bf = float(s22.iloc[0]["close"])
        bl = float(s22.iloc[-1]["close"])
        spy22 = (bl / bf - 1.0) if bf > 0 else None

    return {
        "cagr": _cagr(equity),
        "excess_cagr": bench.get("excess_CAGR"),
        "sharpe": _sharpe(pd.to_numeric(equity["net_return"], errors="coerce")),
        "spy_sharpe": bench.get("benchmark_sharpe"),
        "max_drawdown": _max_dd(pd.to_numeric(equity["equity"], errors="coerce")),
        "turnover": float(pd.to_numeric(equity["turnover"], errors="coerce").mean()) if not equity.empty else None,
        "beta": bench.get("beta"),
        "correlation": bench.get("correlation"),
        "year2022_return": y22,
        "year2022_excess_return": (y22 - spy22) if y22 is not None and spy22 is not None else None,
    }


def _train_test_rows(
    equity: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    top_n: int,
    cost_bps: float,
    rebalance_mode: str,
    variant: str,
) -> list[dict[str, Any]]:
    if equity.empty:
        return []
    split = max(1, int(len(equity) * 0.7))
    blocks = [("train", equity.iloc[:split].copy()), ("test", equity.iloc[split:].copy())]
    rows = []
    for block_name, block in blocks:
        m = _metrics(block, benchmark_df) if not block.empty else {}
        rows.append(
            {
                "top_n": int(top_n),
                "cost_bps": float(cost_bps),
                "rebalance_mode": rebalance_mode,
                "variant": variant,
                "block": block_name,
                "cagr": m.get("cagr"),
                "excess_cagr": m.get("excess_cagr"),
                "sharpe": m.get("sharpe"),
                "max_drawdown": m.get("max_drawdown"),
            }
        )
    return rows


def run(
    data_dir: str | Path = "data/market_data/nasdaq100",
    benchmark: str = "SPY",
    output_dir: str | Path = "research_sandbox/results/cross_sectional_overlay_validation",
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

    grid_rows = []
    yearly_rows = []
    train_test_rows = []

    top_n_values = [5, 10, 20]
    rebalance_values = ["daily", "weekly", "monthly"]
    cost_values = [5.0, 10.0, 20.0, 30.0]

    for top_n in top_n_values:
        for mode in rebalance_values:
            for cost in cost_values:
                base_eq = _simulate(features, universe, benchmark_df, top_n, cost, mode, use_overlay=False)
                ov_eq = _simulate(features, universe, benchmark_df, top_n, cost, mode, use_overlay=True)

                base_m = _metrics(base_eq, benchmark_df)
                ov_m = _metrics(ov_eq, benchmark_df)
                grid_rows.append(
                    {
                        "top_n": int(top_n),
                        "rebalance_mode": mode,
                        "cost_bps": float(cost),
                        "variant": "baseline",
                        **base_m,
                    }
                )
                grid_rows.append(
                    {
                        "top_n": int(top_n),
                        "rebalance_mode": mode,
                        "cost_bps": float(cost),
                        "variant": "high_vol_no_new_buys",
                        **ov_m,
                    }
                )

                for year in sorted(pd.to_datetime(base_eq["date"]).dt.year.dropna().unique()):
                    y = int(year)
                    b = _year_return(base_eq, y)
                    o = _year_return(ov_eq, y)

                    spy = benchmark_df[["date", "close"]].copy()
                    spy["date"] = pd.to_datetime(spy["date"], errors="coerce")
                    sy = spy[spy["date"].dt.year == y].copy()
                    sy_ret = None
                    if len(sy) > 1:
                        sf = float(sy.iloc[0]["close"])
                        sl = float(sy.iloc[-1]["close"])
                        sy_ret = (sl / sf - 1.0) if sf > 0 else None

                    yearly_rows.append(
                        {
                            "year": y,
                            "top_n": int(top_n),
                            "rebalance_mode": mode,
                            "cost_bps": float(cost),
                            "baseline_excess_return": (b - sy_ret) if b is not None and sy_ret is not None else None,
                            "overlay_excess_return": (o - sy_ret) if o is not None and sy_ret is not None else None,
                            "delta_overlay_minus_baseline": ((o - sy_ret) - (b - sy_ret))
                            if b is not None and o is not None and sy_ret is not None
                            else None,
                        }
                    )

                if top_n == 10 and float(cost) == 10.0:
                    train_test_rows.extend(_train_test_rows(base_eq, benchmark_df, top_n, cost, mode, "baseline"))
                    train_test_rows.extend(
                        _train_test_rows(ov_eq, benchmark_df, top_n, cost, mode, "high_vol_no_new_buys")
                    )

    grid_df = pd.DataFrame(grid_rows)
    yearly_df = pd.DataFrame(yearly_rows)
    train_test_df = pd.DataFrame(train_test_rows)

    paired = grid_df.pivot_table(
        index=["top_n", "rebalance_mode", "cost_bps"],
        columns="variant",
        values=["excess_cagr", "max_drawdown", "year2022_return", "year2022_excess_return"],
        aggfunc="first",
    )
    paired.columns = [f"{a}_{b}" for a, b in paired.columns]
    paired = paired.reset_index()
    if not paired.empty:
        paired["improve_excess_cagr"] = (
            paired["excess_cagr_high_vol_no_new_buys"] >= paired["excess_cagr_baseline"]
        )
        paired["improve_max_dd"] = (
            paired["max_drawdown_high_vol_no_new_buys"] >= paired["max_drawdown_baseline"]
        )
        paired["improve_2022"] = (
            paired["year2022_return_high_vol_no_new_buys"] >= paired["year2022_return_baseline"]
        )
        pass_excess = int(paired["improve_excess_cagr"].sum())
        pass_dd = int(paired["improve_max_dd"].sum())
        pass_2022 = int(paired["improve_2022"].sum())
        combo_count = int(len(paired))
    else:
        pass_excess = 0
        pass_dd = 0
        pass_2022 = 0
        combo_count = 0

    yearly_flag = yearly_df.copy()
    yearly_flag = yearly_flag[
        (yearly_flag["top_n"] == 10) & (yearly_flag["cost_bps"] == 10.0)
    ].copy()
    yearly_flag["material_hurt"] = yearly_flag["delta_overlay_minus_baseline"] < -0.03
    hurt_years = (
        yearly_flag[yearly_flag["material_hurt"]]
        .groupby("rebalance_mode")["year"]
        .apply(list)
        .to_dict()
    )

    # Verdict
    if combo_count > 0 and pass_excess >= int(0.65 * combo_count) and pass_dd >= int(0.65 * combo_count) and pass_2022 >= int(0.65 * combo_count):
        verdict = "VALID_OVERLAY"
    elif combo_count > 0 and pass_2022 >= int(0.65 * combo_count) and pass_excess >= int(0.45 * combo_count):
        verdict = "WEAK_OVERLAY"
    elif combo_count > 0 and pass_2022 > pass_excess:
        verdict = "OVERFIT_RISK"
    else:
        verdict = "REJECT_OVERLAY"

    summary = {
        "name": "cross_sectional_overlay_validation",
        "overlay_name": "high_vol_no_new_buys",
        "overlay_rule": "SPY rolling 20-day realized volatility >= top-tercile threshold on signal_date => do not open new positions on next rebalance",
        "base_scoring_formula_unchanged": True,
        "grid_counts": {
            "total_combinations": combo_count,
            "improve_or_preserve_excess_cagr": pass_excess,
            "improve_or_preserve_max_drawdown": pass_dd,
            "improve_or_preserve_2022_return": pass_2022,
        },
        "yearly_material_hurt_flags_topn10_cost10": _json_safe(hurt_years),
        "final_verdict": verdict,
    }

    grid_df.to_csv(out / "overlay_grid.csv", index=False)
    train_test_df.to_csv(out / "overlay_train_test.csv", index=False)
    yearly_df.to_csv(out / "overlay_yearly.csv", index=False)
    (out / "overlay_validation_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    report_lines = [
        "# Cross-Sectional Overlay Validation",
        "",
        "- sandbox-only validation",
        "- base scoring formula unchanged",
        "- overlay: high-vol günlerinde yeni alım yok, mevcut pozisyonlar korunur",
        "",
        "## Summary",
        "",
        json.dumps(_json_safe(summary), indent=2),
        "",
        "## Grid (first rows)",
        "",
        grid_df.head(40).to_csv(index=False),
        "",
        "## Train/Test (top_n=10, cost_bps=10)",
        "",
        train_test_df.to_csv(index=False),
        "",
        "## Yearly Excess (baseline vs overlay)",
        "",
        yearly_df.to_csv(index=False),
        "",
    ]
    (out / "overlay_validation_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps(_json_safe(result), indent=2, allow_nan=False))
