from __future__ import annotations

"""
Fast Signal Diagnostic (v1).

Amaç:
- Replay / paper pipeline çalıştırmadan, tek bir tarih için:
  veri yükle → aday trade üret → yapısal filtre uygula → sinyalleri sırala
  ve entry filtrelerinin (min_recent_return) sinyal sayısını nasıl etkilediğini
  saniyeler içinde görmek.

Kısıtlar:
- Trade simülasyonu yok
- Portföy / equity yok
- Sadece sinyal seviyesi analiz
"""

import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .daily_signal_generator import (
    _assert_required_columns,
    compute_candidate_trades_for_signals,
    filter_valid_signals_for_date,
    rank_signals,
    resolve_effective_signal_date,
)
from .liquidity_filter import filter_data_by_liquidity
from .portfolio_backtest_runner import load_strategy_data
from .structural_filter_research import FilterConfig, _build_filter_columns, _fetch_benchmarks
from .utils import setup_logging


@dataclass
class FastDiagConfig:
    ticker_file: str = "data/tickers_nasdaq100.txt"
    period: str = "6mo"
    as_of_date: Optional[str] = None

    # Strateji giriş frekansı parametreleri (sinyal üretimini etkiler)
    strategy_mode: str = "breakout_volume_momentum_exit"
    exit_mode: str = "n_day_low_exit"
    holding_days: int = 20
    stop_loss: float = 0.06
    breakout_lookback: int = 5
    volume_spike_multiplier: float = 1.2
    exit_lookback: int = 20
    ranking_mode: str = "combined_score"

    # Yapısal filtreler
    market_regime_filter: str = "neutral_and_bullish"
    relative_strength_filter: str = "none"
    trend_quality_filter: str = "none"

    # Entry filtresi taraması
    min_recent_return_values: Tuple[float, ...] = (0.0, 0.01, 0.02, 0.03)

    # Opsiyonel çıktı
    print_tickers: bool = False
    recent_return_lookback: int = 20


def _recent_return_ok(
    df: pd.DataFrame,
    effective_date: pd.Timestamp,
    lookback: int,
    threshold: float,
) -> bool:
    """Close[t]/Close[t-lookback]-1 >= threshold kontrolü."""
    if df is None or df.empty or effective_date not in df.index:
        return False
    try:
        idx = df.index.get_loc(effective_date)
        if isinstance(idx, slice):
            idx = idx.start
        if idx is None or idx < int(lookback):
            return False
        c0 = float(df.iloc[int(idx) - int(lookback)]["Close"])
        c1 = float(df.iloc[int(idx)]["Close"])
        if c0 <= 0:
            return False
        r = (c1 / c0) - 1.0
        return bool(r >= float(threshold))
    except Exception:  # noqa: BLE001
        return False


def _apply_min_recent_return_filter(
    ranked_signals: List[Dict[str, Any]],
    data_by_ticker: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
    lookback: int,
    threshold: float,
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    kept: List[Dict[str, Any]] = []
    kept_t: List[str] = []
    removed_t: List[str] = []
    for s in ranked_signals:
        t = str(s.get("ticker", "")).strip()
        if not t:
            continue
        df = data_by_ticker.get(t)
        if _recent_return_ok(df, effective_date, lookback=lookback, threshold=threshold):
            kept.append(s)
            kept_t.append(t)
        else:
            removed_t.append(t)
    return kept, kept_t, removed_t


def run_fast_signal_diagnostic(cfg: FastDiagConfig) -> None:
    # 1) Veri yükle + likidite + indikatör şeması
    data = load_strategy_data(
        cfg.ticker_file,
        period=cfg.period,
        strategy_mode=cfg.strategy_mode,
        breakout_lookback=cfg.breakout_lookback,
        volume_spike_multiplier=cfg.volume_spike_multiplier,
    )
    if not data:
        raise RuntimeError("Fast diag: veri yüklenemedi (store boş olabilir).")
    data = filter_data_by_liquidity(data)
    if not data:
        raise RuntimeError("Fast diag: likidite filtresi sonrası evren boş.")
    _assert_required_columns(data)

    # 2) Yapısal filtre kolonları (benchmarks + rs + sma200 vb.)
    spy_df, qqq_df = _fetch_benchmarks(cfg.period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)

    # 3) Efektif tarih
    effective_date = resolve_effective_signal_date(data_with_filters, cfg.as_of_date)

    # 4) Aday trade'ler → yapısal filtre → ranking
    trades = compute_candidate_trades_for_signals(
        data_by_ticker=data_with_filters,
        strategy_mode=cfg.strategy_mode,
        holding_days=cfg.holding_days,
        stop_loss=cfg.stop_loss,
        volume_spike_multiplier=cfg.volume_spike_multiplier,
        exit_mode=cfg.exit_mode,
        exit_lookback=cfg.exit_lookback,
        ranking_mode=cfg.ranking_mode,
    )
    filter_cfg = FilterConfig(
        market_regime=cfg.market_regime_filter,
        relative_strength=cfg.relative_strength_filter,
        trend_quality=cfg.trend_quality_filter,
    )
    raw_signals = filter_valid_signals_for_date(
        data_with_filters=data_with_filters,
        trades=trades,
        cfg=filter_cfg,
        signal_date=effective_date,
        ranking_mode=cfg.ranking_mode,
        volume_spike_multiplier=cfg.volume_spike_multiplier,
    )
    ranked = rank_signals(raw_signals)

    signals_before = len(ranked)
    tickers_before = [str(s.get("ticker")) for s in ranked if s.get("ticker")]

    print(f"As-of (efektif) tarih: {effective_date.strftime('%Y-%m-%d')}")
    print(f"signals_before (ranked): {signals_before}")
    print("")

    # 5) min_recent_return sweep
    print("| min_recent_return | signals_before | signals_after |")
    print("| ---------------- | -------------- | ------------ |")
    for thr in cfg.min_recent_return_values:
        if float(thr) <= 0.0:
            after = ranked
            kept_t = tickers_before
            removed_t: List[str] = []
        else:
            after, kept_t, removed_t = _apply_min_recent_return_filter(
                ranked_signals=ranked,
                data_by_ticker=data_with_filters,
                effective_date=effective_date,
                lookback=cfg.recent_return_lookback,
                threshold=float(thr),
            )
        print(f"| {float(thr):.2f} | {signals_before} | {len(after)} |")

        if cfg.print_tickers:
            kept_s = ", ".join(kept_t[:30])
            rem_s = ", ".join(removed_t[:30])
            print(f"  - kept({len(kept_t)}): {kept_s}{' ...' if len(kept_t) > 30 else ''}")
            print(f"  - removed({len(removed_t)}): {rem_s}{' ...' if len(removed_t) > 30 else ''}")
    print("")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fast signal diagnostic (entry filter sweep).")
    p.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    p.add_argument("--period", type=str, default="6mo")
    p.add_argument("--as-of-date", type=str, default=None)
    p.add_argument("--breakout-lookback", type=int, default=5)
    p.add_argument("--volume-spike-multiplier", type=float, default=1.2)
    p.add_argument("--market-regime-filter", type=str, default="neutral_and_bullish")
    p.add_argument("--relative-strength-filter", type=str, default="none")
    p.add_argument("--trend-quality-filter", type=str, default="none")
    p.add_argument("--print-tickers", action="store_true")
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    cfg = FastDiagConfig(
        ticker_file=args.ticker_file,
        period=args.period,
        as_of_date=args.as_of_date,
        breakout_lookback=int(args.breakout_lookback),
        volume_spike_multiplier=float(args.volume_spike_multiplier),
        market_regime_filter=str(args.market_regime_filter),
        relative_strength_filter=str(args.relative_strength_filter),
        trend_quality_filter=str(args.trend_quality_filter),
        print_tickers=bool(args.print_tickers),
    )
    run_fast_signal_diagnostic(cfg)


if __name__ == "__main__":
    main()

