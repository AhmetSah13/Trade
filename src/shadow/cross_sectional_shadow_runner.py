from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.benchmark_metrics import compute_benchmark_relative_metrics
from research_sandbox.data_loader import load_data_dir, load_ohlcv_csv
from src.shadow.cross_sectional_ranking_shadow_strategy import (
    build_shadow_summary_payload,
    build_features,
    compute_overlay_state,
    run_shadow_strategy,
)
from src.shadow.cross_sectional_shadow_report import render_shadow_report
from src.utils.config_loader import load_config


def _load_shadow_config(path: str | Path) -> dict[str, Any]:
    cfg = load_config(path)
    required = [
        "enabled",
        "mode",
        "universe",
        "benchmark_primary",
        "top_n",
        "rebalance",
        "cost_bps",
        "overlay",
        "output_dir",
        "data_dir",
        "benchmark_dir",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Eksik shadow konfig alanlari: {missing}")
    if str(cfg.get("mode")) != "report_only":
        raise ValueError("Bu asamada sadece report_only desteklenir")
    return cfg


def _is_rebalance_due(signal_date: pd.Timestamp, rebalance: str) -> bool:
    if rebalance == "daily":
        return True
    if rebalance == "weekly":
        return signal_date.weekday() == 0
    raise ValueError(f"Desteklenmeyen rebalance: {rebalance}")


def _rank_for_date(features: pd.DataFrame, signal_date: pd.Timestamp, top_n: int) -> pd.DataFrame:
    x = features[features["date"] == signal_date].copy()
    if x.empty:
        return pd.DataFrame(columns=["ticker", "score", "rank", "weight"])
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
    if x.empty:
        return pd.DataFrame(columns=["ticker", "score", "rank", "weight"])
    x["score"] = (
        0.35 * x["relative_momentum_60"]
        + 0.25 * x["mom60"]
        + 0.15 * x["mom20"]
        - 0.10 * x["volatility_20"]
        + 0.10 * x["distance_100dma"]
        - 0.05 * x["pullback5"].abs()
    )
    x = x.sort_values(["score", "ticker"], ascending=[False, True]).head(int(top_n)).copy()
    x["rank"] = range(1, len(x) + 1)
    x["weight"] = 1.0 / float(top_n)
    return x[["ticker", "score", "rank", "weight"]].reset_index(drop=True)


def _safe_float(x: Any) -> Any:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _to_iso_date(ts: Any) -> str | None:
    if ts is None:
        return None
    parsed = pd.to_datetime(ts, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).date().isoformat()


def _run_shadow_mtm(
    universe: pd.DataFrame,
    benchmark: pd.DataFrame,
    top_n: int,
    rebalance: str,
    overlay: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    features = build_features(universe, benchmark)
    dates = sorted(pd.to_datetime(universe["date"]).dropna().unique())
    if len(dates) < 2:
        empty = pd.DataFrame()
        return empty, empty, empty, {"pending_shadow_rebalance_count": 0, "missing_close_count": 0}

    close_df = universe[["date", "ticker", "close"]].copy()
    open_df = universe[["date", "ticker", "open"]].copy()
    close_lookup = {
        (pd.Timestamp(r["date"]), str(r["ticker"])): float(r["close"])
        for _, r in close_df.dropna(subset=["close"]).iterrows()
    }
    open_lookup = {
        (pd.Timestamp(r["date"]), str(r["ticker"])): float(r["open"])
        for _, r in open_df.dropna(subset=["open"]).iterrows()
    }

    prev_close_by_ticker: dict[str, float] = {}
    current_weights: dict[str, float] = {}
    equity = 1.0
    pending_count = 0
    missing_close_count = 0
    equity_rows: list[dict[str, Any]] = []
    rebalance_rows: list[dict[str, Any]] = []

    for i in range(1, len(dates)):
        dt = pd.Timestamp(dates[i])
        signal_date = pd.Timestamp(dates[i - 1])
        overlay_active = False
        if overlay == "high_vol_no_new_buys":
            overlay_active, overlay_threshold, overlay_value = compute_overlay_state(benchmark, signal_date)
        else:
            overlay_threshold, overlay_value = None, None

        rebalance_due = _is_rebalance_due(signal_date, rebalance)
        action = "NO_REBALANCE_DAY"
        pending = False
        target_weights = current_weights.copy()

        if rebalance_due and overlay_active:
            action = "HOLD_EXISTING_ONLY"
        elif rebalance_due:
            ranked = _rank_for_date(features=features, signal_date=signal_date, top_n=top_n)
            if ranked.empty:
                target_weights = {}
                action = "NO_CANDIDATE"
            else:
                desired = {str(r["ticker"]): float(r["weight"]) for _, r in ranked.iterrows()}
                missing_open = [t for t in desired if (dt, t) not in open_lookup]
                if missing_open:
                    pending = True
                    pending_count += 1
                    action = "PENDING_SHADOW_REBALANCE"
                else:
                    target_weights = desired
                    action = "APPLY_REBALANCE"

        gross_return = 0.0
        holding_count = 0
        for ticker, w in target_weights.items():
            c = close_lookup.get((dt, ticker))
            p = prev_close_by_ticker.get(ticker)
            if c is None or p is None or p <= 0:
                if c is None:
                    missing_close_count += 1
                continue
            gross_return += w * (float(c) / float(p) - 1.0)
            holding_count += 1
        equity *= (1.0 + gross_return)

        for ticker in set(target_weights):
            c = close_lookup.get((dt, ticker))
            if c is not None:
                prev_close_by_ticker[ticker] = float(c)
        for ticker in set(current_weights) - set(target_weights):
            prev_close_by_ticker.pop(ticker, None)

        current_weights = target_weights
        equity_rows.append(
            {
                "date": dt.date().isoformat(),
                "signal_date": signal_date.date().isoformat(),
                "equity": equity,
                "daily_return": gross_return,
                "holding_count": holding_count,
                "priced_holding_count": holding_count,
                "position_count": len(current_weights),
                "target_position_count": len(target_weights),
                "overlay_active": bool(overlay_active),
                "rebalance_due": bool(rebalance_due),
                "action": action,
                "pending_shadow_rebalance": bool(pending),
            }
        )
        rebalance_rows.append(
            {
                "date": dt.date().isoformat(),
                "signal_date": signal_date.date().isoformat(),
                "action": action,
                "overlay_active": bool(overlay_active),
                "overlay_threshold": overlay_threshold,
                "overlay_realized_vol_20": overlay_value,
                "target_position_count": len(current_weights),
                "pending_shadow_rebalance": bool(pending),
            }
        )

    latest_date = pd.Timestamp(dates[-1])
    positions_rows: list[dict[str, Any]] = []
    for ticker, w in current_weights.items():
        c = close_lookup.get((latest_date, ticker))
        positions_rows.append(
            {
                "date": latest_date.date().isoformat(),
                "ticker": ticker,
                "weight": w,
                "close": c,
                "market_value": (equity * w) if c is not None else None,
            }
        )

    equity_df = pd.DataFrame(equity_rows)
    positions_df = pd.DataFrame(positions_rows)
    rebalance_df = pd.DataFrame(rebalance_rows)
    warnings = {
        "pending_shadow_rebalance_count": int(pending_count),
        "missing_close_count": int(missing_close_count),
    }
    return positions_df, equity_df, rebalance_df, warnings


def run(config_path: str | Path) -> dict[str, Any]:
    cfg = _load_shadow_config(config_path)
    if not bool(cfg.get("enabled", False)):
        return {"status": "DISABLED"}

    data_dir = Path(str(cfg["data_dir"]))
    benchmark_dir = Path(str(cfg["benchmark_dir"]))
    benchmark_primary = str(cfg["benchmark_primary"]).upper()
    benchmark_path = benchmark_dir / f"{benchmark_primary}.csv"
    if not benchmark_path.exists():
        raise FileNotFoundError(f"Benchmark dosyasi bulunamadi: {benchmark_path}")

    universe = load_data_dir(data_dir)
    benchmark = load_ohlcv_csv(benchmark_path)
    result = run_shadow_strategy(
        universe=universe,
        benchmark=benchmark,
        top_n=int(cfg["top_n"]),
        rebalance=str(cfg["rebalance"]),
        overlay=str(cfg["overlay"]),
    )
    summary = build_shadow_summary_payload(cfg, result)
    summary["cost_bps_reporting_only"] = float(cfg["cost_bps"])
    summary["mode"] = "report_only"

    positions_df, equity_df, rebalance_log_df, mtm_warnings = _run_shadow_mtm(
        universe=universe,
        benchmark=benchmark,
        top_n=int(cfg["top_n"]),
        rebalance=str(cfg["rebalance"]),
        overlay=str(cfg["overlay"]),
    )
    summary["mtm_warnings"] = mtm_warnings

    out = Path(str(cfg["output_dir"]))
    out.mkdir(parents=True, exist_ok=True)

    latest_candidates_path = out / "latest_candidates.csv"
    plan_path = out / "weekly_rebalance_plan.csv"
    metadata_path = out / "run_metadata.json"
    report_path = out / "shadow_report.md"
    positions_path = out / "shadow_positions.csv"
    equity_path = out / "shadow_equity.csv"
    rebalance_log_path = out / "shadow_rebalance_log.csv"
    benchmark_path = out / "benchmark_comparison.json"

    result.latest_candidates.to_csv(latest_candidates_path, index=False)
    result.weekly_rebalance_plan.to_csv(plan_path, index=False)
    positions_df.to_csv(positions_path, index=False)
    equity_df.to_csv(equity_path, index=False)
    rebalance_log_df.to_csv(rebalance_log_path, index=False)

    if not equity_df.empty:
        bench_metrics, _ = compute_benchmark_relative_metrics(
            portfolio_equity=equity_df[["date", "equity"]].copy(),
            benchmark_ohlcv=benchmark,
            benchmark_name=str(cfg["benchmark_primary"]),
        )
        drawdown = (
            (pd.to_numeric(equity_df["equity"], errors="coerce") / pd.to_numeric(equity_df["equity"], errors="coerce").cummax() - 1.0)
            .min()
        )
        bench_summary = {
            "portfolio_total_return": _safe_float(float(equity_df.iloc[-1]["equity"] - 1.0)),
            "benchmark_total_return": _safe_float(float(bench_metrics.get("benchmark_total_return", 0.0))),
            "excess_total_return": _safe_float(
                float(equity_df.iloc[-1]["equity"] - 1.0) - float(bench_metrics.get("benchmark_total_return", 0.0))
            ),
            "portfolio_cagr": _safe_float(bench_metrics.get("portfolio_CAGR")),
            "benchmark_cagr": _safe_float(bench_metrics.get("benchmark_CAGR")),
            "excess_cagr": _safe_float(bench_metrics.get("excess_CAGR")),
            "portfolio_sharpe": _safe_float(bench_metrics.get("portfolio_sharpe")),
            "benchmark_sharpe": _safe_float(bench_metrics.get("benchmark_sharpe")),
            "beta": _safe_float(bench_metrics.get("beta")),
            "correlation": _safe_float(bench_metrics.get("correlation")),
            "portfolio_max_drawdown": _safe_float(float(drawdown)) if pd.notna(drawdown) else None,
        }
    else:
        bench_summary = {
            "portfolio_total_return": None,
            "benchmark_total_return": None,
            "excess_total_return": None,
            "portfolio_cagr": None,
            "benchmark_cagr": None,
            "excess_cagr": None,
            "portfolio_sharpe": None,
            "benchmark_sharpe": None,
            "beta": None,
            "correlation": None,
            "portfolio_max_drawdown": None,
        }
    benchmark_path.write_text(json.dumps(bench_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["benchmark_comparison"] = bench_summary
    ticker_max_map: dict[str, pd.Timestamp] = {}
    if not universe.empty and {"ticker", "date"}.issubset(universe.columns):
        uni_dates = universe[["ticker", "date"]].copy()
        uni_dates["date"] = pd.to_datetime(uni_dates["date"], errors="coerce")
        uni_dates = uni_dates.dropna(subset=["ticker", "date"])
        if not uni_dates.empty:
            grouped = uni_dates.groupby("ticker")["date"].max()
            ticker_max_map = {str(k): pd.Timestamp(v) for k, v in grouped.items()}
    universe_latest_ts = max(ticker_max_map.values()) if ticker_max_map else None
    universe_common_latest_ts = min(ticker_max_map.values()) if ticker_max_map else None
    benchmark_latest_ts = None
    if not benchmark.empty and "date" in benchmark.columns:
        bench_dates = pd.to_datetime(benchmark["date"], errors="coerce").dropna()
        if not bench_dates.empty:
            benchmark_latest_ts = pd.Timestamp(bench_dates.max())
    expected_latest_signal_ts = None
    if universe_common_latest_ts is not None and benchmark_latest_ts is not None:
        expected_latest_signal_ts = min(universe_common_latest_ts, benchmark_latest_ts)
    latest_plan_signal_date = None
    if not result.weekly_rebalance_plan.empty and "signal_date" in result.weekly_rebalance_plan.columns:
        plan_dates = pd.to_datetime(result.weekly_rebalance_plan["signal_date"], errors="coerce").dropna()
        if not plan_dates.empty:
            latest_plan_signal_date = pd.Timestamp(plan_dates.max()).date().isoformat()
    latest_applied_signal_date = None
    latest_equity_date = None
    if not equity_df.empty:
        applied_dates = pd.to_datetime(equity_df["signal_date"], errors="coerce").dropna()
        equity_dates = pd.to_datetime(equity_df["date"], errors="coerce").dropna()
        if not applied_dates.empty:
            latest_applied_signal_date = pd.Timestamp(applied_dates.max()).date().isoformat()
        if not equity_dates.empty:
            latest_equity_date = pd.Timestamp(equity_dates.max()).date().isoformat()
    summary["latest_signal_date"] = summary.get("signal_date")
    summary["latest_plan_signal_date"] = latest_plan_signal_date
    summary["latest_applied_signal_date"] = latest_applied_signal_date
    summary["latest_equity_date"] = latest_equity_date
    summary["universe_latest_date"] = _to_iso_date(universe_latest_ts)
    summary["universe_common_latest_date"] = _to_iso_date(universe_common_latest_ts)
    summary["benchmark_latest_date"] = _to_iso_date(benchmark_latest_ts)
    summary["expected_latest_signal_date"] = _to_iso_date(expected_latest_signal_ts)
    stale_tickers = []
    if universe_latest_ts is not None:
        for ticker, ticker_latest in sorted(ticker_max_map.items()):
            if ticker_latest < universe_latest_ts:
                stale_tickers.append(
                    {
                        "ticker": ticker,
                        "latest_date": _to_iso_date(ticker_latest),
                    }
                )
    summary["stale_ticker_count"] = len(stale_tickers)
    summary["stale_ticker_examples"] = stale_tickers[:5]
    latest_signal_ts = pd.to_datetime(summary.get("latest_signal_date"), errors="coerce")
    expected_signal_ts = pd.to_datetime(summary.get("expected_latest_signal_date"), errors="coerce")
    freshness_status = "MISMATCH"
    if pd.notna(latest_signal_ts) and pd.notna(expected_signal_ts):
        if latest_signal_ts == expected_signal_ts:
            freshness_status = "FRESH"
        elif latest_signal_ts < expected_signal_ts:
            freshness_status = "STALE"
        else:
            freshness_status = "MISMATCH"
    summary["data_freshness_status"] = freshness_status

    metadata_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    report_text = render_shadow_report(
        config=cfg,
        summary=summary,
        latest_candidates=result.latest_candidates,
        rebalance_plan=result.weekly_rebalance_plan,
        positions=positions_df,
        equity=equity_df,
        rebalance_log=rebalance_log_df,
        benchmark_comparison=bench_summary,
    )
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "status": "SUCCESS" if freshness_status == "FRESH" else "WARNING_STALE_DATA",
        "output_dir": str(out),
        "overlay_active": bool(summary.get("overlay_active", False)),
        "selected_tickers": summary.get("selected_tickers", []),
        "signal_date": summary.get("signal_date"),
        "data_freshness_status": freshness_status,
        "latest_positions": positions_df["ticker"].tolist() if not positions_df.empty else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-sectional shadow runner")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
