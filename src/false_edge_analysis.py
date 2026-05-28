# -*- coding: utf-8 -*-
"""
False Edge Detection Pipeline — Araştırma modülü.
Strateji getirisinin gerçek sinyal yapısından mı yoksa rastgele artefaktlardan mı
geldiğini test etmek için üç analiz: rastgele giriş, sinyal karıştırma, Monte Carlo işlem sırası.
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    BACKTEST_SETTINGS,
    EXIT_SETTINGS,
    VALID_EXIT_MODES,
    VALID_STRATEGY_MODES,
)
from .backtest import (
    Trade,
    _generate_trades_for_ticker,
    apply_pead_v1_score_ranking,
    run_simple_strategy_backtest,
    simulate_exit_from_entry,
)
from .portfolio_simulation_runner import _load_and_enrich_data
from .utils import setup_logging

logger = logging.getLogger(__name__)


# --- Yardımcılar ---


def _get_baseline_trades_and_summary(
    data_by_ticker: Dict[str, pd.DataFrame],
    holding_days: int,
    stop_loss: float,
    strategy_mode: str,
    exit_mode: Optional[str],
    volume_spike_multiplier: Optional[float],
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
) -> Tuple[List[Trade], Dict[str, float]]:
    """Gerçek strateji ile trade listesi ve özet metrikleri üretir."""
    commission = BACKTEST_SETTINGS.commission_per_trade
    slippage_pct = BACKTEST_SETTINGS.slippage_pct
    mode = (strategy_mode or "").strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = "breakout_volume_momentum_exit"

    trades: List[Trade] = []
    for ticker, df in data_by_ticker.items():
        ticker_trades = _generate_trades_for_ticker(
            ticker=ticker,
            df=df,
            holding_days=holding_days,
            stop_loss=stop_loss,
            commission=commission,
            slippage_pct=slippage_pct,
            strategy_mode=mode,
            volume_spike_multiplier=volume_spike_multiplier,
            ranking_mode="baseline",
            exit_mode=exit_mode,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        trades.extend(ticker_trades)

    trades = apply_pead_v1_score_ranking(trades, mode)

    if not trades:
        return [], {
            "total_trades": 0,
            "win_rate": 0.0,
            "mean_return": 0.0,
            "median_return": 0.0,
            "std_return": 0.0,
            "cumulative_return": 0.0,
            "max_drawdown": 0.0,
        }

    returns = np.array([t.return_pct for t in trades], dtype=float)
    wins = np.sum(returns > 0)
    equity = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(equity)
    dd = (equity - running_max) / running_max
    max_dd = float(np.min(dd))

    return trades, {
        "total_trades": len(trades),
        "win_rate": wins / len(returns),
        "mean_return": float(np.mean(returns)),
        "median_return": float(np.median(returns)),
        "std_return": float(np.std(returns)),
        "cumulative_return": float(equity[-1] - 1.0),
        "max_drawdown": max_dd,
    }


def _entry_indices_for_ticker(df: pd.DataFrame, min_bars_after: int = 1) -> np.ndarray:
    """Ticker için geçerli giriş bar indeksleri (en az min_bars_after bar sonrası kalmak koşuluyla)."""
    n = len(df)
    if n <= min_bars_after + 1:
        return np.array([], dtype=int)
    # Giriş 0..n-1-min_bars_after aralığında olabilir; çıkış en az bir bar sonra.
    return np.arange(0, n - min_bars_after, dtype=int)


# --- Test 1: Rastgele Giriş ---


def run_random_entry_test(
    data_by_ticker: Dict[str, pd.DataFrame],
    holding_days: int,
    stop_loss: float,
    exit_mode: Optional[str],
    strategy_mode: str,
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
    n_simulations: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Girişi rastgele günlerle değiştirir; çıkış mantığı aynı kalır.
    Ticker başına çakışmayan pozisyonlar: bir sonraki giriş, önceki çıkıştan sonra.
    """
    rng = np.random.default_rng(seed)
    commission = BACKTEST_SETTINGS.commission_per_trade
    slippage_pct = BACKTEST_SETTINGS.slippage_pct
    mode = (strategy_mode or "").strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = "breakout_volume_momentum_exit"

    run_returns: List[float] = []
    run_cumulative_returns: List[float] = []
    tickers = list(data_by_ticker.keys())

    for _ in range(n_simulations):
        all_trade_returns: List[float] = []
        for ticker in tickers:
            df = data_by_ticker[ticker]
            if df.empty or "Close" not in df.columns:
                continue
            valid = _entry_indices_for_ticker(df, min_bars_after=1)
            if len(valid) == 0:
                continue
            # Rastgele giriş sırası (tekrarsız)
            order = rng.permutation(valid)
            next_available_bar = 0
            for idx in order:
                if idx < next_available_bar:
                    continue
                try:
                    exit_idx, _, _, ret = simulate_exit_from_entry(
                        df=df,
                        entry_index=int(idx),
                        holding_days=holding_days,
                        stop_loss=stop_loss,
                        commission=commission,
                        slippage_pct=slippage_pct,
                        exit_mode=exit_mode,
                        strategy_mode=mode,
                        atr_period=atr_period,
                        atr_multiplier=atr_multiplier,
                        exit_lookback=exit_lookback,
                        take_profit_pct=take_profit_pct,
                    )
                except (ValueError, KeyError):
                    continue
                all_trade_returns.append(ret)
                next_available_bar = exit_idx + 1

        if all_trade_returns:
            run_returns.append(float(np.mean(all_trade_returns)))
            cum = float(np.prod(1.0 + np.array(all_trade_returns, dtype=float)) - 1.0)
            run_cumulative_returns.append(cum)
        else:
            run_returns.append(0.0)
            run_cumulative_returns.append(0.0)

    arr = np.array(run_returns)
    return {
        "test": "random_entry",
        "n_simulations": n_simulations,
        "mean_return": float(np.mean(arr)),
        "median_return": float(np.median(arr)),
        "std_return": float(np.std(arr)) if len(arr) > 1 else 0.0,
        "best_run": float(np.max(arr)),
        "worst_run": float(np.min(arr)),
        "runs": run_returns,
        "run_cumulative_returns": run_cumulative_returns,
    }


# --- Test 2a: Time Shuffle (ticker içinde zaman karıştırma) ---


def run_time_shuffle_test(
    data_by_ticker: Dict[str, pd.DataFrame],
    trades: List[Trade],
    holding_days: int,
    stop_loss: float,
    exit_mode: Optional[str],
    strategy_mode: str,
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
    n_simulations: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Ticker sabit; her ticker için sinyal sayısı sabit; giriş tarihleri o ticker'ın
    geçerli işlem günleri içinde rastgele yeniden atanır. Zamanlama edge'ini test eder.
    """
    if not trades:
        return _empty_shuffle_result("time_shuffle", n_simulations)

    rng = np.random.default_rng(seed)
    commission = BACKTEST_SETTINGS.commission_per_trade
    slippage_pct = BACKTEST_SETTINGS.slippage_pct
    mode = (strategy_mode or "").strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = "breakout_volume_momentum_exit"

    # Ticker başına trade sayısı ve o ticker için geçerli giriş indeksleri
    ticker_counts: Dict[str, int] = defaultdict(int)
    for t in trades:
        ticker_counts[t.ticker] += 1

    run_returns_list: List[List[float]] = []
    for _ in range(n_simulations):
        sim_returns: List[float] = []
        for ticker, count in ticker_counts.items():
            if ticker not in data_by_ticker:
                continue
            df = data_by_ticker[ticker]
            valid = _entry_indices_for_ticker(df, min_bars_after=1)
            if len(valid) == 0:
                continue
            n_sample = min(count, len(valid))
            chosen = rng.choice(valid, size=n_sample, replace=False)
            for idx in chosen:
                try:
                    _, _, _, ret = simulate_exit_from_entry(
                        df=df,
                        entry_index=int(idx),
                        holding_days=holding_days,
                        stop_loss=stop_loss,
                        commission=commission,
                        slippage_pct=slippage_pct,
                        exit_mode=exit_mode,
                        strategy_mode=mode,
                        atr_period=atr_period,
                        atr_multiplier=atr_multiplier,
                        exit_lookback=exit_lookback,
                        take_profit_pct=take_profit_pct,
                    )
                except (ValueError, KeyError):
                    continue
                sim_returns.append(ret)
        run_returns_list.append(sim_returns if sim_returns else [0.0])

    all_means = [float(np.mean(r)) if r else 0.0 for r in run_returns_list]
    return {
        "test": "time_shuffle",
        "n_simulations": n_simulations,
        "mean_return": float(np.mean(all_means)),
        "median_return": float(np.median(all_means)),
        "std_return": float(np.std(all_means)) if len(all_means) > 1 else 0.0,
        "runs": all_means,
    }


def _empty_shuffle_result(test: str, n_simulations: int) -> Dict[str, Any]:
    return {
        "test": test,
        "n_simulations": n_simulations,
        "mean_return": 0.0,
        "median_return": 0.0,
        "std_return": 0.0,
        "runs": [],
    }


# --- Test 2b: Cross-Sectional Reassignment (ticker–tarih eşlemesini evren içinde karıştırma) ---


def run_cross_sectional_reassignment_test(
    data_by_ticker: Dict[str, pd.DataFrame],
    trades: List[Trade],
    holding_days: int,
    stop_loss: float,
    exit_mode: Optional[str],
    strategy_mode: str,
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
    n_simulations: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Gerçek giriş tarihleri havuzu korunur; (ticker, tarih) eşlemesi evren genelinde
    rastgele yeniden atanır. Ticker seçim edge'ini test eder.
    """
    if not trades:
        return _empty_shuffle_result("cross_sectional_reassignment", n_simulations)

    rng = np.random.default_rng(seed)
    commission = BACKTEST_SETTINGS.commission_per_trade
    slippage_pct = BACKTEST_SETTINGS.slippage_pct
    mode = (strategy_mode or "").strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = "breakout_volume_momentum_exit"

    ticker_dates: List[Tuple[str, pd.Timestamp]] = [
        (t.ticker, t.entry_date) for t in trades
    ]
    n_trades = len(ticker_dates)
    run_returns_list: List[List[float]] = []

    for _ in range(n_simulations):
        shuffled_dates = rng.permutation([d for _, d in ticker_dates])
        new_pairs = [
            (ticker_dates[i][0], pd.Timestamp(shuffled_dates[i]))
            for i in range(n_trades)
        ]
        sim_returns: List[float] = []
        for ticker, entry_date in new_pairs:
            if ticker not in data_by_ticker:
                continue
            df = data_by_ticker[ticker]
            try:
                loc = df.index.get_indexer([entry_date], method="nearest")[0]
                if loc < 0 or loc >= len(df) - 1:
                    continue
                entry_index = int(loc)
            except Exception:  # pylint: disable=broad-except
                continue
            try:
                _, _, _, ret = simulate_exit_from_entry(
                    df=df,
                    entry_index=entry_index,
                    holding_days=holding_days,
                    stop_loss=stop_loss,
                    commission=commission,
                    slippage_pct=slippage_pct,
                    exit_mode=exit_mode,
                    strategy_mode=mode,
                    atr_period=atr_period,
                    atr_multiplier=atr_multiplier,
                    exit_lookback=exit_lookback,
                    take_profit_pct=take_profit_pct,
                )
            except (ValueError, KeyError):
                continue
            sim_returns.append(ret)
        run_returns_list.append(sim_returns if sim_returns else [0.0])

    all_means = [float(np.mean(r)) if r else 0.0 for r in run_returns_list]
    return {
        "test": "cross_sectional_reassignment",
        "n_simulations": n_simulations,
        "mean_return": float(np.mean(all_means)),
        "median_return": float(np.median(all_means)),
        "std_return": float(np.std(all_means)) if len(all_means) > 1 else 0.0,
        "runs": all_means,
    }


# --- Geriye dönük uyumluluk: eski tek sinyal karıştırma testi (cross_sectional ile aynı mantık) ---


def run_signal_shuffle_test(
    data_by_ticker: Dict[str, pd.DataFrame],
    trades: List[Trade],
    holding_days: int,
    stop_loss: float,
    exit_mode: Optional[str],
    strategy_mode: str,
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
    n_simulations: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Geriye dönük uyumluluk: cross_sectional_reassignment ile aynı testi çalıştırır."""
    return run_cross_sectional_reassignment_test(
        data_by_ticker, trades, holding_days, stop_loss, exit_mode, strategy_mode,
        atr_period, atr_multiplier, exit_lookback, take_profit_pct, n_simulations, seed,
    )


# --- Bootstrap (yerine koyarak örnekleme) ---


def run_bootstrap_test(
    trades: List[Trade],
    n_simulations: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Gerçek işlem getirilerinden yerine koyarak örnekleme yapar; her run'da equity curve
    ve birikimli getiri / max drawdown hesaplanır. Sonuçların belirli bir örnekle ne kadar
    bağımlı olduğunu gösterir.
    """
    if not trades:
        return _empty_bootstrap_result("bootstrap", n_simulations)

    returns = np.array([t.return_pct for t in trades], dtype=float)
    rng = np.random.default_rng(seed)
    n = len(returns)

    final_equities: List[float] = []
    cumulative_returns: List[float] = []
    max_drawdowns: List[float] = []

    for _ in range(n_simulations):
        idx = rng.integers(0, n, size=n)
        sampled = returns[idx]
        equity = np.cumprod(1.0 + sampled)
        final_equities.append(float(equity[-1]))
        cumulative_returns.append(float(equity[-1] - 1.0))
        running_max = np.maximum.accumulate(equity)
        dd = (equity - running_max) / running_max
        max_drawdowns.append(float(np.min(dd)))

    return {
        "test": "bootstrap",
        "n_simulations": n_simulations,
        "median_return": float(np.median(cumulative_returns)),
        "p5_return": float(np.percentile(cumulative_returns, 5)),
        "p95_return": float(np.percentile(cumulative_returns, 95)),
        "median_max_drawdown": float(np.median(max_drawdowns)),
        "p5_max_drawdown": float(np.percentile(max_drawdowns, 5)),
        "p95_max_drawdown": float(np.percentile(max_drawdowns, 95)),
        "final_equities": final_equities,
        "max_drawdowns": max_drawdowns,
    }


def _empty_bootstrap_result(test: str, n_simulations: int) -> Dict[str, Any]:
    return {
        "test": test,
        "n_simulations": n_simulations,
        "median_return": 0.0,
        "p5_return": 0.0,
        "p95_return": 0.0,
        "median_max_drawdown": 0.0,
        "p5_max_drawdown": 0.0,
        "p95_max_drawdown": 0.0,
        "final_equities": [],
        "max_drawdowns": [],
    }


# --- Block Bootstrap ---


def run_block_bootstrap_test(
    trades: List[Trade],
    n_simulations: int,
    block_size: int = 5,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    İşlem getirilerini ardışık bloklar halinde örnekler (yerine koyarak).
    Yerel bağımlılık / seri yapısını kısmen korur. Block bootstrap çok kötüleşiyorsa
    edge seri kümelenmesine kırılgan olabilir.
    """
    if not trades:
        return _empty_bootstrap_result("block_bootstrap", n_simulations)

    returns = np.array([t.return_pct for t in trades], dtype=float)
    rng = np.random.default_rng(seed)
    n = len(returns)
    if block_size >= n:
        block_size = max(1, n // 2)
    n_blocks = (n + block_size - 1) // block_size

    final_equities: List[float] = []
    cumulative_returns: List[float] = []
    max_drawdowns: List[float] = []

    for _ in range(n_simulations):
        blocks: List[np.ndarray] = []
        for _ in range(n_blocks):
            start = rng.integers(0, max(1, n - block_size + 1))
            blocks.append(returns[start : start + block_size])
        sampled = np.concatenate(blocks)[:n]
        equity = np.cumprod(1.0 + sampled)
        final_equities.append(float(equity[-1]))
        cumulative_returns.append(float(equity[-1] - 1.0))
        running_max = np.maximum.accumulate(equity)
        dd = (equity - running_max) / running_max
        max_drawdowns.append(float(np.min(dd)))

    return {
        "test": "block_bootstrap",
        "n_simulations": n_simulations,
        "block_size": block_size,
        "median_return": float(np.median(cumulative_returns)),
        "p5_return": float(np.percentile(cumulative_returns, 5)),
        "p95_return": float(np.percentile(cumulative_returns, 95)),
        "median_max_drawdown": float(np.median(max_drawdowns)),
        "p5_max_drawdown": float(np.percentile(max_drawdowns, 5)),
        "p95_max_drawdown": float(np.percentile(max_drawdowns, 95)),
        "final_equities": final_equities,
        "max_drawdowns": max_drawdowns,
    }


# --- Test 3: Monte Carlo İşlem Sırası ---


def run_monte_carlo_trade_order_test(
    trades: List[Trade],
    n_simulations: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Gerçek işlem getirilerinin sırasını rastgele yeniden sıralayıp equity curve ve
    max drawdown dağılımını üretir.
    """
    if not trades:
        return {
            "test": "monte_carlo_trade_order",
            "n_simulations": n_simulations,
            "median_equity": 1.0,
            "p5_equity": 1.0,
            "p95_equity": 1.0,
            "median_max_drawdown": 0.0,
            "p5_max_drawdown": 0.0,
            "p95_max_drawdown": 0.0,
            "returns_list": [],
        }

    returns = np.array([t.return_pct for t in trades], dtype=float)
    rng = np.random.default_rng(seed)

    final_equities: List[float] = []
    max_drawdowns: List[float] = []

    for _ in range(n_simulations):
        shuffled = rng.permutation(returns)
        equity = np.cumprod(1.0 + shuffled)
        final_equities.append(float(equity[-1]))
        running_max = np.maximum.accumulate(equity)
        dd = (equity - running_max) / running_max
        max_drawdowns.append(float(np.min(dd)))

    fe = np.array(final_equities)
    md = np.array(max_drawdowns)
    return {
        "test": "monte_carlo_trade_order",
        "n_simulations": n_simulations,
        "median_equity": float(np.median(fe)),
        "p5_equity": float(np.percentile(fe, 5)),
        "p95_equity": float(np.percentile(fe, 95)),
        "median_max_drawdown": float(np.median(md)),
        "p5_max_drawdown": float(np.percentile(md, 5)),
        "p95_max_drawdown": float(np.percentile(md, 95)),
        "final_equities": final_equities,
        "max_drawdowns": max_drawdowns,
    }


# --- Edge confidence (kural tabanlı sınıflandırma) ---

# Edge confidence kuralları: sayısal skor 0–100 ve etiket.
# Kesinlik iddia etmez; sadece sağlamlık / falsification aracı olarak kullanılır.

EDGE_LABEL_STRONG = "strong_candidate"
EDGE_LABEL_PROMISING_FRAGILE = "promising_but_fragile"
EDGE_LABEL_WEAK = "weak_signal"
EDGE_LABEL_SPURIOUS = "likely_spurious"

# Eşikler (oranlar): baseline ile kontrol arasındaki fark
GAP_THRESHOLD_STRONG = 0.015   # baseline - kontrol en az ~%1.5 daha iyi
GAP_THRESHOLD_WEAK = 0.005    # en az ~%0.5 daha iyi, yoksa zayıf/spurious
MIN_TRADES_STRONG = 20
MIN_TRADES_PROMISING = 10


def compute_edge_confidence(
    baseline_mean_return: float,
    baseline_cumulative_return: float,
    baseline_max_drawdown: float,
    baseline_total_trades: int,
    random_entry_mean_return: float,
    time_shuffle_mean_return: float,
    cross_sectional_mean_return: float,
    monte_carlo_p5_equity: float,
    monte_carlo_median_max_drawdown: float,
    bootstrap_p5_return: float,
    bootstrap_median_max_drawdown: float,
    block_bootstrap_p5_return: float,
    block_bootstrap_median_max_drawdown: float,
) -> Tuple[float, str]:
    """
    Kural tabanlı edge güven skoru (0–100) ve etiket döndürür.
    Detaylı kurallar docs/FALSE_EDGE_PIPELINE.md içinde açıklanır.
    """
    n = baseline_total_trades
    gap_random = baseline_mean_return - random_entry_mean_return
    gap_time = baseline_mean_return - time_shuffle_mean_return
    gap_cross = baseline_mean_return - cross_sectional_mean_return

    score = 50.0
    if gap_random >= GAP_THRESHOLD_STRONG:
        score += 12
    elif gap_random >= GAP_THRESHOLD_WEAK:
        score += 5
    elif gap_random < 0:
        score -= 15

    if gap_time >= GAP_THRESHOLD_STRONG:
        score += 10
    elif gap_time >= GAP_THRESHOLD_WEAK:
        score += 3
    elif gap_time < 0:
        score -= 10

    if gap_cross >= GAP_THRESHOLD_STRONG:
        score += 10
    elif gap_cross >= GAP_THRESHOLD_WEAK:
        score += 3
    elif gap_cross < 0:
        score -= 10

    DRAWDOWN_SEVERE = -0.15
    DRAWDOWN_ACCEPTABLE = -0.08
    if monte_carlo_p5_equity < 0.8 or monte_carlo_median_max_drawdown < DRAWDOWN_SEVERE:
        score -= 12
    elif monte_carlo_median_max_drawdown < DRAWDOWN_ACCEPTABLE:
        score -= 5

    if bootstrap_p5_return < -0.2 or bootstrap_median_max_drawdown < DRAWDOWN_SEVERE:
        score -= 8
    elif bootstrap_median_max_drawdown < DRAWDOWN_ACCEPTABLE:
        score -= 3

    if block_bootstrap_p5_return < -0.2 or block_bootstrap_median_max_drawdown < DRAWDOWN_SEVERE:
        score -= 8
    elif block_bootstrap_median_max_drawdown < DRAWDOWN_ACCEPTABLE:
        score -= 3

    if n < MIN_TRADES_PROMISING:
        score -= 10
    elif n >= MIN_TRADES_STRONG:
        score += 5

    score = max(0.0, min(100.0, score))

    if score >= 70 and gap_random >= GAP_THRESHOLD_STRONG and n >= MIN_TRADES_PROMISING:
        if (monte_carlo_median_max_drawdown < DRAWDOWN_SEVERE or
                bootstrap_median_max_drawdown < DRAWDOWN_SEVERE):
            label = EDGE_LABEL_PROMISING_FRAGILE
        else:
            label = EDGE_LABEL_STRONG
    elif score >= 50 and (gap_random >= GAP_THRESHOLD_WEAK or gap_time >= GAP_THRESHOLD_WEAK):
        label = EDGE_LABEL_PROMISING_FRAGILE if score < 60 else EDGE_LABEL_WEAK
    elif score >= 35:
        label = EDGE_LABEL_WEAK
    else:
        label = EDGE_LABEL_SPURIOUS

    return (float(score), label)


def run_all_false_edge_tests(
    ticker_file: str | Path,
    period: str,
    strategy_mode: str,
    exit_mode: Optional[str],
    holding_days: int,
    stop_loss: float,
    n_simulations: int = 100,
    block_size: int = 5,
    breakout_lookback: int = 20,
    volume_spike_multiplier: Optional[float] = None,
    atr_period: Optional[int] = None,
    atr_multiplier: Optional[float] = None,
    exit_lookback: Optional[int] = None,
    take_profit_pct: Optional[float] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Tüm false edge testlerini çalıştırır: rastgele giriş, time shuffle, cross-sectional,
    Monte Carlo işlem sırası, bootstrap, block bootstrap. Edge confidence skoru hesaplanır.
    Çıktı: section bazlı detay DataFrame (rapor ve detay CSV için).
    """
    data_by_ticker = _load_and_enrich_data(
        ticker_file, period, breakout_lookback, strategy_mode
    )
    if not data_by_ticker:
        logger.warning("Veri yüklenemedi veya boş.")
        return pd.DataFrame()

    atr_p = atr_period if atr_period is not None else EXIT_SETTINGS.atr_period
    atr_m = atr_multiplier if atr_multiplier is not None else EXIT_SETTINGS.atr_multiplier
    exit_lb = exit_lookback if exit_lookback is not None else EXIT_SETTINGS.exit_lookback
    tp_pct = take_profit_pct if take_profit_pct is not None else EXIT_SETTINGS.take_profit_pct

    trades, baseline = _get_baseline_trades_and_summary(
        data_by_ticker=data_by_ticker,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        exit_mode=exit_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        atr_period=atr_p,
        atr_multiplier=atr_m,
        exit_lookback=exit_lb,
        take_profit_pct=tp_pct,
    )

    r1 = run_random_entry_test(
        data_by_ticker=data_by_ticker,
        holding_days=holding_days,
        stop_loss=stop_loss,
        exit_mode=exit_mode,
        strategy_mode=strategy_mode,
        atr_period=atr_p,
        atr_multiplier=atr_m,
        exit_lookback=exit_lb,
        take_profit_pct=tp_pct,
        n_simulations=n_simulations,
        seed=seed,
    )

    r2_time = run_time_shuffle_test(
        data_by_ticker=data_by_ticker,
        trades=trades,
        holding_days=holding_days,
        stop_loss=stop_loss,
        exit_mode=exit_mode,
        strategy_mode=strategy_mode,
        atr_period=atr_p,
        atr_multiplier=atr_m,
        exit_lookback=exit_lb,
        take_profit_pct=tp_pct,
        n_simulations=n_simulations,
        seed=seed,
    )
    r2_cross = run_cross_sectional_reassignment_test(
        data_by_ticker=data_by_ticker,
        trades=trades,
        holding_days=holding_days,
        stop_loss=stop_loss,
        exit_mode=exit_mode,
        strategy_mode=strategy_mode,
        atr_period=atr_p,
        atr_multiplier=atr_m,
        exit_lookback=exit_lb,
        take_profit_pct=tp_pct,
        n_simulations=n_simulations,
        seed=seed,
    )
    r3 = run_monte_carlo_trade_order_test(
        trades=trades,
        n_simulations=n_simulations,
        seed=seed,
    )
    r_boot = run_bootstrap_test(trades=trades, n_simulations=n_simulations, seed=seed)
    r_block = run_block_bootstrap_test(
        trades=trades,
        n_simulations=n_simulations,
        block_size=block_size,
        seed=seed,
    )

    # Edge confidence (bootstrap birikimli getiri = median_return; p5 = bootstrap_p5_return)
    edge_score, edge_label = compute_edge_confidence(
        baseline_mean_return=baseline["mean_return"],
        baseline_cumulative_return=baseline["cumulative_return"],
        baseline_max_drawdown=baseline["max_drawdown"],
        baseline_total_trades=baseline["total_trades"],
        random_entry_mean_return=r1["mean_return"],
        time_shuffle_mean_return=r2_time["mean_return"],
        cross_sectional_mean_return=r2_cross["mean_return"],
        monte_carlo_p5_equity=r3["p5_equity"],
        monte_carlo_median_max_drawdown=r3["median_max_drawdown"],
        bootstrap_p5_return=r_boot["p5_return"],
        bootstrap_median_max_drawdown=r_boot["median_max_drawdown"],
        block_bootstrap_p5_return=r_block["p5_return"],
        block_bootstrap_median_max_drawdown=r_block["median_max_drawdown"],
    )

    rows = [
        {"section": "baseline", "total_trades": baseline["total_trades"], "win_rate": baseline["win_rate"],
         "mean_return": baseline["mean_return"], "median_return": baseline["median_return"],
         "std_return": baseline["std_return"], "cumulative_return": baseline["cumulative_return"],
         "max_drawdown": baseline["max_drawdown"]},
        {"section": "random_entry", "n_simulations": r1["n_simulations"], "mean_return": r1["mean_return"],
         "median_return": r1["median_return"], "std_return": r1["std_return"],
         "best_run": r1["best_run"], "worst_run": r1["worst_run"]},
        {"section": "time_shuffle", "n_simulations": r2_time["n_simulations"], "mean_return": r2_time["mean_return"],
         "median_return": r2_time["median_return"], "std_return": r2_time["std_return"]},
        {"section": "cross_sectional_reassignment", "n_simulations": r2_cross["n_simulations"],
         "mean_return": r2_cross["mean_return"], "median_return": r2_cross["median_return"],
         "std_return": r2_cross["std_return"]},
        {"section": "signal_shuffle", "n_simulations": r2_cross["n_simulations"], "mean_return": r2_cross["mean_return"],
         "median_return": r2_cross["median_return"], "std_return": r2_cross["std_return"]},
        {"section": "monte_carlo_trade_order", "n_simulations": r3["n_simulations"],
         "median_equity": r3["median_equity"], "p5_equity": r3["p5_equity"], "p95_equity": r3["p95_equity"],
         "median_max_drawdown": r3["median_max_drawdown"], "p5_max_drawdown": r3["p5_max_drawdown"],
         "p95_max_drawdown": r3["p95_max_drawdown"]},
        {"section": "bootstrap", "n_simulations": r_boot["n_simulations"], "median_return": r_boot["median_return"],
         "p5_return": r_boot["p5_return"], "p95_return": r_boot["p95_return"],
         "median_max_drawdown": r_boot["median_max_drawdown"], "p5_max_drawdown": r_boot["p5_max_drawdown"],
         "p95_max_drawdown": r_boot["p95_max_drawdown"]},
        {"section": "block_bootstrap", "n_simulations": r_block["n_simulations"], "block_size": r_block["block_size"],
         "median_return": r_block["median_return"], "p5_return": r_block["p5_return"], "p95_return": r_block["p95_return"],
         "median_max_drawdown": r_block["median_max_drawdown"], "p5_max_drawdown": r_block["p5_max_drawdown"],
         "p95_max_drawdown": r_block["p95_max_drawdown"]},
    ]

    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())
    for r in rows:
        for k in all_keys:
            if k not in r:
                r[k] = None

    result_df = pd.DataFrame(rows)
    result_df["strategy_mode"] = strategy_mode
    result_df["exit_mode"] = exit_mode or ""
    result_df["holding_days"] = holding_days
    result_df["stop_loss"] = stop_loss
    result_df["period"] = period
    result_df["ticker_file"] = str(ticker_file)
    result_df["edge_confidence_score"] = edge_score
    result_df["edge_confidence_label"] = edge_label

    return result_df


def build_false_edge_summary_row(result_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Detay DataFrame'den tek satırlık özet sözlük üretir (stratejiler arası karşılaştırma CSV'si için).
    """
    def _get(section: str, key: str, default: Any = None) -> Any:
        sub = result_df.loc[result_df["section"] == section]
        if sub.empty:
            return default
        val = sub.iloc[0].get(key)
        return default if (val is None or (isinstance(val, float) and pd.isna(val))) else val

    baseline = "baseline"
    return {
        "strategy_name": f"{_get(baseline, 'strategy_mode', '')}_{_get(baseline, 'exit_mode', '')}",
        "ticker_file": _get(baseline, "ticker_file", ""),
        "period": _get(baseline, "period", ""),
        "strategy_mode": _get(baseline, "strategy_mode", ""),
        "exit_mode": _get(baseline, "exit_mode", ""),
        "holding_days": _get(baseline, "holding_days"),
        "stop_loss": _get(baseline, "stop_loss"),
        "simulation_count": _get("random_entry", "n_simulations"),
        "baseline_total_trades": _get(baseline, "total_trades"),
        "baseline_win_rate": _get(baseline, "win_rate"),
        "baseline_mean_return": _get(baseline, "mean_return"),
        "baseline_cumulative_return": _get(baseline, "cumulative_return"),
        "baseline_max_drawdown": _get(baseline, "max_drawdown"),
        "random_entry_mean_return": _get("random_entry", "mean_return"),
        "random_entry_median_return": _get("random_entry", "median_return"),
        "random_entry_std_return": _get("random_entry", "std_return"),
        "time_shuffle_mean_return": _get("time_shuffle", "mean_return"),
        "time_shuffle_median_return": _get("time_shuffle", "median_return"),
        "time_shuffle_std_return": _get("time_shuffle", "std_return"),
        "cross_sectional_mean_return": _get("cross_sectional_reassignment", "mean_return"),
        "cross_sectional_median_return": _get("cross_sectional_reassignment", "median_return"),
        "cross_sectional_std_return": _get("cross_sectional_reassignment", "std_return"),
        "monte_carlo_median_final_equity": _get("monte_carlo_trade_order", "median_equity"),
        "monte_carlo_p05_final_equity": _get("monte_carlo_trade_order", "p5_equity"),
        "monte_carlo_p95_final_equity": _get("monte_carlo_trade_order", "p95_equity"),
        "monte_carlo_median_max_drawdown": _get("monte_carlo_trade_order", "median_max_drawdown"),
        "bootstrap_median_return": _get("bootstrap", "median_return"),
        "bootstrap_p05_return": _get("bootstrap", "p5_return"),
        "bootstrap_p95_return": _get("bootstrap", "p95_return"),
        "bootstrap_median_max_drawdown": _get("bootstrap", "median_max_drawdown"),
        "block_bootstrap_median_return": _get("block_bootstrap", "median_return"),
        "block_bootstrap_p05_return": _get("block_bootstrap", "p5_return"),
        "block_bootstrap_p95_return": _get("block_bootstrap", "p95_return"),
        "block_bootstrap_median_max_drawdown": _get("block_bootstrap", "median_max_drawdown"),
        "edge_confidence_label": _get(baseline, "edge_confidence_label"),
        "edge_confidence_score": _get(baseline, "edge_confidence_score"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="False Edge analizi: rastgele giriş, sinyal karıştırma, Monte Carlo işlem sırası."
    )
    parser.add_argument("--ticker-file", type=str, required=True,
                        help="Ticker listesi dosyası (örn. data/tickers_semiconductors.txt)")
    parser.add_argument("--period", type=str, default="5y",
                        help="Veri periyodu (örn. 5y, 2y)")
    parser.add_argument("--strategy-mode", type=str,
                        default="breakout_volume_momentum_exit",
                        help="Strateji giriş modu")
    parser.add_argument("--exit-mode", type=str, default="momentum_sma20",
                        help="Çıkış modu (exit_rules)")
    parser.add_argument("--holding-days", type=int, default=7,
                        help="Maksimum tutma günü")
    parser.add_argument("--stop-loss", type=float, default=0.06,
                        help="Stop loss oranı (örn. 0.06 = %%6)")
    parser.add_argument("--simulations", type=int, default=100,
                        help="Her test için simülasyon sayısı")
    parser.add_argument("--block-size", type=int, default=5,
                        help="Block bootstrap blok boyutu (varsayılan 5)")
    parser.add_argument("--output", type=str, default="outputs/false_edge_tests.csv",
                        help="Detay çıktı CSV yolu (section bazlı)")
    parser.add_argument("--summary-output", type=str, default=None,
                        help="Özet tek satır CSV yolu (stratejiler arası karşılaştırma)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Rastgelelik tohumu (tekrarlanabilirlik)")
    parser.add_argument("--breakout-lookback", type=int, default=20,
                        help="Kırılma lookback günü")
    parser.add_argument("--volume-spike-multiplier", type=float, default=None,
                        help="Hacim spike çarpanı (varsayılan ayardan)")
    parser.add_argument("--atr-period", type=int, default=None,
                        help="ATR periyodu (exit modları için)")
    parser.add_argument("--atr-multiplier", type=float, default=None,
                        help="ATR çarpanı")
    parser.add_argument("--exit-lookback", type=int, default=None,
                        help="Exit lookback (n_day_low vb.)")
    parser.add_argument("--take-profit-pct", type=float, default=None,
                        help="Take profit yüzdesi (take_profit_stop_loss modu)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Detaylı log")
    args = parser.parse_args()

    setup_logging()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    exit_mode = args.exit_mode.strip() if args.exit_mode else None
    if exit_mode and exit_mode.lower() not in VALID_EXIT_MODES:
        logger.warning("Bilinmeyen exit_mode '%s'; momentum_sma20 kullanılacak.", exit_mode)
        exit_mode = "momentum_sma20"

    df = run_all_false_edge_tests(
        ticker_file=args.ticker_file,
        period=args.period,
        strategy_mode=args.strategy_mode,
        exit_mode=exit_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        n_simulations=args.simulations,
        block_size=args.block_size,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        atr_period=args.atr_period,
        atr_multiplier=args.atr_multiplier,
        exit_lookback=args.exit_lookback,
        take_profit_pct=args.take_profit_pct,
        seed=args.seed,
    )

    if df.empty:
        logger.error("Sonuç üretilemedi.")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Sonuçlar kaydedildi: %s", out_path)

    if args.summary_output:
        summary_row = build_false_edge_summary_row(df)
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary_row]).to_csv(summary_path, index=False)
        logger.info("Özet satır kaydedildi: %s", summary_path)


if __name__ == "__main__":
    main()
