from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.benchmark_metrics import compute_benchmark_relative_metrics
from research_sandbox.cross_sectional_ranking_v1 import build_features
from research_sandbox.data_loader import load_data_dir, load_ohlcv_csv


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
    b = benchmark_df[["date", "close"]].copy().sort_values("date")
    b["ret1"] = b["close"].pct_change()
    b["vol20"] = b["ret1"].rolling(20, min_periods=20).std(ddof=0)
    threshold = float(b["vol20"].quantile(2 / 3)) if b["vol20"].notna().any() else None
    high_vol = {}
    for _, r in b.iterrows():
        d = pd.Timestamp(r["date"])
        if threshold is None or pd.isna(r["vol20"]):
            high_vol[d] = False
        else:
            high_vol[d] = bool(float(r["vol20"]) >= threshold)
    return high_vol, threshold


def _simulate_overlay(
    features: pd.DataFrame,
    universe: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    top_n: int,
    cost_bps: float,
    rebalance_mode: str,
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

        if high_vol_map.get(signal_date, False) and _rebalance_due(signal_date, rebalance_mode):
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
                "net_return": net,
                "turnover": turnover,
                "holdings": len(target),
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


def _train_test_excess(equity: pd.DataFrame, benchmark_df: pd.DataFrame) -> tuple[float | None, float | None]:
    if equity.empty:
        return None, None
    split = max(1, int(len(equity) * 0.7))
    train = equity.iloc[:split].copy()
    test = equity.iloc[split:].copy()
    train_b, _ = compute_benchmark_relative_metrics(train[["date", "equity"]].copy(), benchmark_df, benchmark_name="B")
    test_b, _ = compute_benchmark_relative_metrics(test[["date", "equity"]].copy(), benchmark_df, benchmark_name="B")
    return train_b.get("excess_CAGR"), test_b.get("excess_CAGR")


def _inventory_universe(universe_dir: Path) -> dict[str, Any]:
    csvs = sorted(universe_dir.glob("*.csv"))
    rows = []
    for fp in csvs:
        try:
            df = pd.read_csv(fp)
            cols_map = {str(c).lower(): str(c) for c in df.columns}
            date_col = cols_map.get("date")
            if date_col is None:
                rows.append(
                    {
                        "ticker": fp.stem,
                        "rows": len(df),
                        "min_date": None,
                        "max_date": None,
                        "missing_ohlcv_cols": True,
                    }
                )
                continue
            dt = pd.to_datetime(df[date_col], errors="coerce")
            need = {"open", "high", "low", "close", "volume"}
            missing_cols = not need.issubset(set(cols_map.keys()))
            rows.append(
                {
                    "ticker": fp.stem,
                    "rows": int(len(df)),
                    "min_date": dt.min().date().isoformat() if dt.notna().any() else None,
                    "max_date": dt.max().date().isoformat() if dt.notna().any() else None,
                    "missing_ohlcv_cols": bool(missing_cols),
                }
            )
        except Exception:
            rows.append(
                {
                    "ticker": fp.stem,
                    "rows": None,
                    "min_date": None,
                    "max_date": None,
                    "missing_ohlcv_cols": True,
                }
            )
    detail = pd.DataFrame(rows)
    if detail.empty:
        return {
            "ticker_count": 0,
            "min_date": None,
            "max_date": None,
            "missing_ohlcv_ticker_count": 0,
            "median_rows": None,
            "tickers": [],
        }
    return {
        "ticker_count": int(len(detail)),
        "min_date": detail["min_date"].dropna().min() if detail["min_date"].notna().any() else None,
        "max_date": detail["max_date"].dropna().max() if detail["max_date"].notna().any() else None,
        "missing_ohlcv_ticker_count": int(detail["missing_ohlcv_cols"].sum()),
        "median_rows": float(detail["rows"].dropna().median()) if detail["rows"].notna().any() else None,
        "tickers": sorted(detail["ticker"].tolist()),
    }


def run(
    market_data_root: str | Path = "data/market_data",
    output_dir: str | Path = "research_sandbox/results/cross_sectional_oos_universe_validation",
) -> dict[str, Any]:
    root = Path(market_data_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    universe_dirs = [d for d in sorted(root.iterdir()) if d.is_dir() and d.name != "benchmarks"]
    benchmark_dir = root / "benchmarks"
    if not benchmark_dir.exists():
        raise ValueError("benchmarks klasoru bulunamadi")

    benchmark_files = {p.stem.upper(): p for p in benchmark_dir.glob("*.csv")}

    inventory_rows = []
    for udir in universe_dirs:
        inv = _inventory_universe(udir)
        inventory_rows.append(
            {
                "universe": udir.name,
                "ticker_count": inv["ticker_count"],
                "min_date": inv["min_date"],
                "max_date": inv["max_date"],
                "missing_ohlcv_ticker_count": inv["missing_ohlcv_ticker_count"],
                "median_rows": inv["median_rows"],
            }
        )
    inv_df = pd.DataFrame(inventory_rows)
    inv_df.to_csv(out / "universe_inventory.csv", index=False)

    grid_rows = []
    yearly_rows = []

    top_n_values = [10, 20]
    rebalance_values = ["daily", "weekly"]
    cost_values = [10.0, 20.0]

    # Her evrende SPY benchmark zorunlu, NASDAQ100 icin QQQ de ek karsilastirma
    for udir in universe_dirs:
        universe_name = udir.name
        universe = load_data_dir(udir)

        benchmarks = ["SPY"] if "SPY" in benchmark_files else []
        if universe_name.lower() == "nasdaq100" and "QQQ" in benchmark_files:
            benchmarks.append("QQQ")
        for bench_name in benchmarks:
            benchmark_df = load_ohlcv_csv(benchmark_files[bench_name])
            features = build_features(universe, benchmark_df)

            for top_n in top_n_values:
                for mode in rebalance_values:
                    for cost in cost_values:
                        eq = _simulate_overlay(features, universe, benchmark_df, top_n, cost, mode)
                        bench_metrics, _ = compute_benchmark_relative_metrics(
                            eq[["date", "equity"]].copy(),
                            benchmark_df,
                            benchmark_name=bench_name,
                        )
                        train_excess, test_excess = _train_test_excess(eq, benchmark_df)

                        # worst year excess
                        year_excess_list = []
                        years = sorted(pd.to_datetime(eq["date"]).dt.year.dropna().unique())
                        for year in years:
                            y = int(year)
                            py = _year_return(eq, y)
                            by = _year_return(
                                pd.DataFrame(
                                    {
                                        "date": benchmark_df["date"],
                                        "equity": benchmark_df["close"] / float(benchmark_df.iloc[0]["close"]),
                                    }
                                ),
                                y,
                            )
                            ex = (py - by) if py is not None and by is not None else None
                            year_excess_list.append(ex)
                            yearly_rows.append(
                                {
                                    "universe": universe_name,
                                    "benchmark": bench_name,
                                    "top_n": int(top_n),
                                    "rebalance_mode": mode,
                                    "cost_bps": float(cost),
                                    "year": y,
                                    "portfolio_return": py,
                                    "benchmark_return": by,
                                    "excess_return": ex,
                                }
                            )
                        valid_excess = [v for v in year_excess_list if isinstance(v, (int, float))]
                        worst_year_excess = min(valid_excess) if valid_excess else None

                        grid_rows.append(
                            {
                                "universe": universe_name,
                                "benchmark": bench_name,
                                "top_n": int(top_n),
                                "rebalance_mode": mode,
                                "cost_bps": float(cost),
                                "overlay": "high_vol_no_new_buys",
                                "portfolio_cagr": _cagr(eq),
                                "benchmark_cagr": bench_metrics.get("benchmark_CAGR"),
                                "excess_cagr": bench_metrics.get("excess_CAGR"),
                                "sharpe": _sharpe(pd.to_numeric(eq["net_return"], errors="coerce")),
                                "benchmark_sharpe": bench_metrics.get("benchmark_sharpe"),
                                "max_drawdown": _max_dd(pd.to_numeric(eq["equity"], errors="coerce")),
                                "beta": bench_metrics.get("beta"),
                                "correlation": bench_metrics.get("correlation"),
                                "turnover": float(pd.to_numeric(eq["turnover"], errors="coerce").mean()) if not eq.empty else None,
                                "train_excess_cagr": train_excess,
                                "test_excess_cagr": test_excess,
                                "worst_year_excess": worst_year_excess,
                            }
                        )

    grid_df = pd.DataFrame(grid_rows)
    yearly_df = pd.DataFrame(yearly_rows)
    grid_df.to_csv(out / "oos_grid.csv", index=False)
    yearly_df.to_csv(out / "oos_yearly.csv", index=False)

    matrix_df = grid_df.copy()
    if not matrix_df.empty:
        matrix_df = matrix_df.rename(
            columns={
                "rebalance_mode": "rebalance",
                "excess_cagr": "full_excess_cagr",
            }
        )
        matrix_df["sharpe_delta"] = (
            pd.to_numeric(matrix_df["sharpe"], errors="coerce")
            - pd.to_numeric(matrix_df["benchmark_sharpe"], errors="coerce")
        )
        matrix_df["pass_full_excess"] = pd.to_numeric(matrix_df["full_excess_cagr"], errors="coerce") > 0
        matrix_df["pass_test_excess"] = pd.to_numeric(matrix_df["test_excess_cagr"], errors="coerce") > 0
        matrix_df["pass_sharpe_delta"] = pd.to_numeric(matrix_df["sharpe_delta"], errors="coerce") > 0
        matrix_df["pass_worst_year_threshold"] = pd.to_numeric(matrix_df["worst_year_excess"], errors="coerce") > -0.20
        matrix_df["overall_pass"] = (
            matrix_df["pass_full_excess"]
            & matrix_df["pass_test_excess"]
            & matrix_df["pass_sharpe_delta"]
            & matrix_df["pass_worst_year_threshold"]
        )
        matrix_cols = [
            "universe",
            "benchmark",
            "top_n",
            "rebalance",
            "cost_bps",
            "full_excess_cagr",
            "test_excess_cagr",
            "sharpe_delta",
            "worst_year_excess",
            "pass_full_excess",
            "pass_test_excess",
            "pass_sharpe_delta",
            "pass_worst_year_threshold",
            "overall_pass",
        ]
        matrix_df = matrix_df[matrix_cols].sort_values(
            ["overall_pass", "full_excess_cagr", "test_excess_cagr"],
            ascending=[False, False, False],
        )
    matrix_df.to_csv(out / "oos_pass_fail_matrix.csv", index=False)

    # Verdict
    if grid_df.empty:
        verdict = "INCONCLUSIVE"
        pass_rate = 0.0
    else:
        ok = grid_df[
            (grid_df["excess_cagr"] > 0)
            & (grid_df["test_excess_cagr"] > 0)
        ]
        pass_rate = float(len(ok) / len(grid_df))
        if pass_rate >= 0.65:
            verdict = "PASSES_OOS_UNIVERSE_GATE"
        elif pass_rate >= 0.35:
            verdict = "WEAK_OOS"
        else:
            verdict = "FAILS_OOS"

    strongest = []
    weakest = []
    failure_pattern = {
        "qqq_fail_count": 0,
        "spy_fail_count": 0,
        "daily_fail_count": 0,
        "weekly_fail_count": 0,
        "cost_10_fail_count": 0,
        "cost_20_fail_count": 0,
        "topn_10_fail_count": 0,
        "topn_20_fail_count": 0,
    }
    if not matrix_df.empty:
        strongest = (
            matrix_df.sort_values(
                ["overall_pass", "full_excess_cagr", "test_excess_cagr", "sharpe_delta"],
                ascending=[False, False, False, False],
            )
            .head(3)
            .to_dict(orient="records")
        )
        weakest = (
            matrix_df.sort_values(
                ["overall_pass", "full_excess_cagr", "test_excess_cagr", "worst_year_excess"],
                ascending=[True, True, True, True],
            )
            .head(3)
            .to_dict(orient="records")
        )
        fail_df = matrix_df[~matrix_df["overall_pass"]].copy()
        failure_pattern = {
            "qqq_fail_count": int((fail_df["benchmark"] == "QQQ").sum()),
            "spy_fail_count": int((fail_df["benchmark"] == "SPY").sum()),
            "daily_fail_count": int((fail_df["rebalance"] == "daily").sum()),
            "weekly_fail_count": int((fail_df["rebalance"] == "weekly").sum()),
            "cost_10_fail_count": int((fail_df["cost_bps"] == 10.0).sum()),
            "cost_20_fail_count": int((fail_df["cost_bps"] == 20.0).sum()),
            "topn_10_fail_count": int((fail_df["top_n"] == 10).sum()),
            "topn_20_fail_count": int((fail_df["top_n"] == 20).sum()),
        }

    worst_by_universe = (
        yearly_df.groupby(["universe", "benchmark"])["excess_return"].min().reset_index().to_dict(orient="records")
        if not yearly_df.empty
        else []
    )
    summary = {
        "name": "cross_sectional_oos_universe_validation",
        "market_data_root": str(root),
        "universes_tested": sorted([d.name for d in universe_dirs]),
        "benchmarks_detected": sorted(list(benchmark_files.keys())),
        "fixed_settings": {
            "top_n": top_n_values,
            "rebalance_mode": rebalance_values,
            "cost_bps": cost_values,
            "overlay": "high_vol_no_new_buys",
        },
        "pass_rate_excess_and_test_excess_positive": pass_rate,
        "worst_year_excess_by_universe": _json_safe(worst_by_universe),
        "strongest_3": _json_safe(strongest),
        "weakest_3": _json_safe(weakest),
        "failure_pattern": _json_safe(failure_pattern),
        "survivorship_bias_warning": "Eger evren dosyalari guncel bilesenlerden olusuyorsa survivorship bias riski vardir; sonuclar canliya tasima oncesi point-in-time evrenle tekrar dogrulanmalidir.",
        "final_verdict": verdict,
    }
    (out / "oos_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    heatmap_lines = [
        "# OOS Pass/Fail Heatmap Ozeti",
        "",
        "## En guclu 3 kombinasyon",
        "",
        pd.DataFrame(strongest).to_csv(index=False) if strongest else "yok",
        "",
        "## En zayif 3 kombinasyon",
        "",
        pd.DataFrame(weakest).to_csv(index=False) if weakest else "yok",
        "",
        "## Ortak basarisizlik paterni",
        "",
        json.dumps(_json_safe(failure_pattern), indent=2),
        "",
        "## Matris (tam)",
        "",
        matrix_df.to_csv(index=False) if not matrix_df.empty else "yok",
    ]
    (out / "oos_heatmap_summary.md").write_text("\n".join(heatmap_lines), encoding="utf-8")

    lines = [
        "# OOS ve Universe Robustness Validation",
        "",
        "- sandbox-only analiz",
        "- base scoring formula degistirilmedi",
        "- overlay: high_vol_no_new_buys",
        "- not: high-vol rejimde rebalance gununde yeni alim yok, mevcut pozisyonlar korunur",
        "",
        "## Summary",
        "",
        json.dumps(_json_safe(summary), indent=2),
        "",
        "## Universe Inventory",
        "",
        inv_df.to_csv(index=False),
        "",
        "## OOS Grid",
        "",
        grid_df.to_csv(index=False),
        "",
        "## Pass/Fail Heatmap Ozeti",
        "",
        "### En guclu kombinasyonlar",
        "",
        pd.DataFrame(strongest).to_csv(index=False) if strongest else "yok",
        "",
        "### En zayif kombinasyonlar",
        "",
        pd.DataFrame(weakest).to_csv(index=False) if weakest else "yok",
        "",
        "### Ortak basarisizlik paterni",
        "",
        json.dumps(_json_safe(failure_pattern), indent=2),
        "",
        "## OOS Yearly Excess",
        "",
        yearly_df.to_csv(index=False),
        "",
    ]
    (out / "oos_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps(_json_safe(result), indent=2, allow_nan=False))
