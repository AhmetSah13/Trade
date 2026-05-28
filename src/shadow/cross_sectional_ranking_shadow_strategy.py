from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class ShadowStrategyResult:
    latest_candidates: pd.DataFrame
    weekly_rebalance_plan: pd.DataFrame
    signal_date: pd.Timestamp | None
    overlay_active: bool
    missing_data_counts: dict[str, int]


def build_features(universe: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    spy = benchmark[["date", "close"]].copy().rename(columns={"close": "benchmark_close"})
    spy = spy.sort_values("date")
    spy["benchmark_mom60"] = spy["benchmark_close"] / spy["benchmark_close"].shift(60) - 1.0

    df = universe.copy().sort_values(["ticker", "date"])
    df["mom60"] = df.groupby("ticker")["close"].transform(lambda s: s / s.shift(60) - 1.0)
    df["mom20"] = df.groupby("ticker")["close"].transform(lambda s: s / s.shift(20) - 1.0)
    df["pullback5"] = df.groupby("ticker")["close"].transform(lambda s: s / s.shift(5) - 1.0)
    df["ma100"] = df.groupby("ticker")["close"].transform(lambda s: s.rolling(100, min_periods=100).mean())
    df["distance_100dma"] = df["close"] / df["ma100"] - 1.0
    df["ret1"] = df.groupby("ticker")["close"].pct_change()
    df["volatility_20"] = df.groupby("ticker")["ret1"].transform(lambda s: s.rolling(20, min_periods=20).std(ddof=0))
    df["avg_vol20_shifted"] = df.groupby("ticker")["volume"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1)
    )
    df["liquidity_ok"] = (df["close"] >= 5.0) & (df["avg_vol20_shifted"] >= 100_000.0)

    df = df.merge(spy[["date", "benchmark_mom60"]], on="date", how="left")
    df["relative_momentum_60"] = df["mom60"] - df["benchmark_mom60"]
    return df


def compute_overlay_state(
    benchmark: pd.DataFrame,
    signal_date: pd.Timestamp | None,
) -> tuple[bool, float | None, float | None]:
    if signal_date is None:
        return False, None, None
    x = benchmark[["date", "close"]].copy().sort_values("date")
    x["ret1"] = x["close"].pct_change()
    x["realized_vol_20"] = x["ret1"].rolling(20, min_periods=20).std(ddof=0)
    if x["realized_vol_20"].dropna().empty:
        return False, None, None
    threshold = float(x["realized_vol_20"].quantile(2 / 3))
    row = x[x["date"] == pd.Timestamp(signal_date)]
    if row.empty or pd.isna(row.iloc[-1]["realized_vol_20"]):
        return False, threshold, None
    current_vol = float(row.iloc[-1]["realized_vol_20"])
    return bool(current_vol >= threshold), threshold, current_vol


def _is_rebalance_due(signal_date: pd.Timestamp | None, rebalance: str) -> bool:
    if signal_date is None:
        return False
    if rebalance == "daily":
        return True
    if rebalance == "weekly":
        return signal_date.weekday() == 0
    raise ValueError(f"Desteklenmeyen rebalance: {rebalance}")


def run_shadow_strategy(
    universe: pd.DataFrame,
    benchmark: pd.DataFrame,
    top_n: int,
    rebalance: str,
    overlay: str,
) -> ShadowStrategyResult:
    features = build_features(universe, benchmark)
    signal_date = pd.to_datetime(features["date"], errors="coerce").max() if not features.empty else None

    required_cols = [
        "relative_momentum_60",
        "mom60",
        "mom20",
        "volatility_20",
        "distance_100dma",
        "pullback5",
    ]
    latest = features[features["date"] == signal_date].copy() if signal_date is not None else pd.DataFrame()
    if not latest.empty:
        latest = latest[latest["liquidity_ok"]].copy()
    missing_data_counts = {col: int(latest[col].isna().sum()) if col in latest.columns else 0 for col in required_cols}
    if not latest.empty:
        latest = latest.dropna(subset=required_cols).copy()

    if latest.empty:
        candidates = pd.DataFrame(
            columns=[
                "signal_date",
                "ticker",
                "score",
                "rank",
                "relative_momentum_60",
                "mom60",
                "mom20",
                "volatility_20",
                "distance_100dma",
                "pullback5",
                "liquidity_ok",
                "overlay_active",
            ]
        )
    else:
        latest["score"] = (
            0.35 * latest["relative_momentum_60"]
            + 0.25 * latest["mom60"]
            + 0.15 * latest["mom20"]
            - 0.10 * latest["volatility_20"]
            + 0.10 * latest["distance_100dma"]
            - 0.05 * latest["pullback5"].abs()
        )
        latest = latest.sort_values(["score", "ticker"], ascending=[False, True]).copy()
        latest["rank"] = range(1, len(latest) + 1)
        candidates = latest.head(int(top_n)).copy()
        candidates["signal_date"] = pd.Timestamp(signal_date).date().isoformat()
        candidates = candidates[
            [
                "signal_date",
                "ticker",
                "score",
                "rank",
                "relative_momentum_60",
                "mom60",
                "mom20",
                "volatility_20",
                "distance_100dma",
                "pullback5",
                "liquidity_ok",
            ]
        ]

    overlay_active = False
    overlay_threshold = None
    overlay_value = None
    if overlay == "high_vol_no_new_buys":
        overlay_active, overlay_threshold, overlay_value = compute_overlay_state(benchmark=benchmark, signal_date=signal_date)
    candidates["overlay_active"] = bool(overlay_active)

    rebalance_due = _is_rebalance_due(signal_date, rebalance)
    if not rebalance_due:
        action = "NO_REBALANCE_DAY"
    elif overlay_active:
        action = "HOLD_EXISTING_ONLY"
    else:
        action = "SELECT_NEW_BUYS"

    if action == "SELECT_NEW_BUYS":
        plan = candidates[["signal_date", "ticker", "rank", "score"]].copy()
        plan["action"] = action
    else:
        plan = pd.DataFrame(
            [
                {
                    "signal_date": pd.Timestamp(signal_date).date().isoformat() if signal_date is not None else None,
                    "ticker": None,
                    "rank": None,
                    "score": None,
                    "action": action,
                }
            ]
        )
    plan["overlay_active"] = bool(overlay_active)
    plan["overlay_threshold"] = overlay_threshold
    plan["overlay_realized_vol_20"] = overlay_value

    return ShadowStrategyResult(
        latest_candidates=candidates.reset_index(drop=True),
        weekly_rebalance_plan=plan.reset_index(drop=True),
        signal_date=signal_date,
        overlay_active=bool(overlay_active),
        missing_data_counts=missing_data_counts,
    )


def build_shadow_summary_payload(config: dict[str, Any], result: ShadowStrategyResult) -> dict[str, Any]:
    return {
        "mode": str(config.get("mode", "report_only")),
        "universe": str(config.get("universe", "")),
        "benchmark_primary": str(config.get("benchmark_primary", "")),
        "top_n": int(config.get("top_n", 10)),
        "rebalance": str(config.get("rebalance", "weekly")),
        "overlay": str(config.get("overlay", "high_vol_no_new_buys")),
        "signal_date": result.signal_date.date().isoformat() if result.signal_date is not None else None,
        "overlay_active": bool(result.overlay_active),
        "selected_tickers": result.latest_candidates["ticker"].tolist() if not result.latest_candidates.empty else [],
        "missing_data_counts": result.missing_data_counts,
        "safety_boundaries": [
            "SHADOW_ONLY",
            "NO_ORDERS",
            "NO_BROKER",
            "NO_EXECUTION_SIMULATOR",
            "NO_LIVE_GATE_IMPACT",
            "REPORT_ONLY",
        ],
    }
