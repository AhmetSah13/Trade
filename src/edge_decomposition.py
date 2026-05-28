# -*- coding: utf-8 -*-
"""
Edge Decomposition Framework — Araştırma ve tanı modülü.
Strateji getirisinin hangi katmanlardan (giriş, çıkış, portföy, evren, rejim) geldiğini izole eder.
Çekirdek strateji mantığı değiştirilmez; mevcut backtest ve portföy altyapısı kullanılır.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import EXIT_SETTINGS, VALID_EXIT_MODES, VALID_STRATEGY_MODES
from .backtest import run_portfolio_backtest, run_simple_strategy_backtest
from .false_edge_analysis import run_random_entry_test
from .main import compute_spy_benchmark_return
from .portfolio_simulation_runner import _load_and_enrich_data
from .utils import setup_logging

logger = logging.getLogger(__name__)


def _summary_to_dict(s) -> Dict[str, float]:
    """BacktestSummary veya dict -> metrik sözlüğü."""
    if hasattr(s, "cumulative_return"):
        return {
            "cumulative_return": s.cumulative_return,
            "max_drawdown": s.max_drawdown,
            "total_trades": s.total_trades,
            "win_rate": s.win_rate,
            "average_return": s.average_return,
        }
    return dict(s) if isinstance(s, dict) else {}


# --- Layer 1: Entry contribution ---

ENTRY_CONTROL_MODES = ("breakout_only", "volume_and_trend")


def _run_entry_layer(
    data_by_ticker: Dict[str, pd.DataFrame],
    holding_days: int,
    stop_loss: float,
    exit_mode: Optional[str],
    strategy_mode: str,
    volume_spike_multiplier: Optional[float],
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
    random_n_simulations: int,
    seed: Optional[int],
) -> Dict[str, Dict[str, float]]:
    """Baseline + rastgele giriş + breakout_only + volume_and_trend getirilerini döndürür."""
    results: Dict[str, Dict[str, float]] = {}

    baseline = run_simple_strategy_backtest(
        data_by_ticker,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        exit_mode=exit_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        atr_period=atr_period,
        atr_multiplier=atr_multiplier,
        exit_lookback=exit_lookback,
        take_profit_pct=take_profit_pct,
    )
    results["baseline"] = _summary_to_dict(baseline)

    rnd = run_random_entry_test(
        data_by_ticker=data_by_ticker,
        holding_days=holding_days,
        stop_loss=stop_loss,
        exit_mode=exit_mode,
        strategy_mode=strategy_mode,
        atr_period=atr_period,
        atr_multiplier=atr_multiplier,
        exit_lookback=exit_lookback,
        take_profit_pct=take_profit_pct,
        n_simulations=random_n_simulations,
        seed=seed,
    )
    run_cum = rnd.get("run_cumulative_returns") or []
    random_cum = float(np.median(run_cum)) if run_cum else 0.0
    results["random_entry"] = {
        "cumulative_return": random_cum,
        "max_drawdown": 0.0,
        "total_trades": baseline.total_trades,
        "win_rate": 0.0,
        "average_return": rnd.get("mean_return", 0.0),
    }

    for mode in ENTRY_CONTROL_MODES:
        if mode not in VALID_STRATEGY_MODES:
            continue
        s = run_simple_strategy_backtest(
            data_by_ticker,
            holding_days=holding_days,
            stop_loss=stop_loss,
            strategy_mode=mode,
            exit_mode=exit_mode,
            volume_spike_multiplier=volume_spike_multiplier,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        results[mode] = _summary_to_dict(s)

    return results


# --- Layer 2: Exit contribution ---

EXIT_MODES_TO_TEST = [
    "momentum_sma20",
    "time_exit",
    "atr_trailing",
    "n_day_low_exit",
    "hybrid_momentum_time",
]


def _run_exit_layer(
    data_by_ticker: Dict[str, pd.DataFrame],
    holding_days: int,
    stop_loss: float,
    strategy_mode: str,
    volume_spike_multiplier: Optional[float],
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
) -> Dict[str, Dict[str, float]]:
    """Her exit_mode için getiri özeti."""
    results: Dict[str, Dict[str, float]] = {}
    for em in EXIT_MODES_TO_TEST:
        if em not in VALID_EXIT_MODES:
            continue
        s = run_simple_strategy_backtest(
            data_by_ticker,
            holding_days=holding_days,
            stop_loss=stop_loss,
            strategy_mode=strategy_mode,
            exit_mode=em,
            volume_spike_multiplier=volume_spike_multiplier,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        results[em] = _summary_to_dict(s)
    return results


# --- Layer 3: Portfolio contribution ---

def _run_portfolio_layer(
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
) -> Dict[str, Dict[str, float]]:
    """Tek pozisyon (simple backtest) vs max_positions=3, 5."""
    results: Dict[str, Dict[str, float]] = {}

    single = run_simple_strategy_backtest(
        data_by_ticker,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        exit_mode=exit_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        atr_period=atr_period,
        atr_multiplier=atr_multiplier,
        exit_lookback=exit_lookback,
        take_profit_pct=take_profit_pct,
    )
    results["single_position"] = _summary_to_dict(single)

    for max_pos in (3, 5):
        pf = run_portfolio_backtest(
            data_by_ticker,
            holding_days=holding_days,
            stop_loss=stop_loss,
            max_positions=max_pos,
            strategy_mode=strategy_mode,
            exit_mode=exit_mode,
            volume_spike_multiplier=volume_spike_multiplier,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
            rng=None,
        )
        results[f"max_positions_{max_pos}"] = _summary_to_dict(pf)

    return results


# --- Layer 4: Universe contribution ---

def _run_universe_layer(
    ticker_files: List[Path],
    period: str,
    breakout_lookback: int,
    strategy_mode: str,
    holding_days: int,
    stop_loss: float,
    exit_mode: Optional[str],
    volume_spike_multiplier: Optional[float],
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
) -> Dict[str, Dict[str, float]]:
    """Her ticker dosyası (evren) için aynı stratejiyi çalıştırır."""
    results: Dict[str, Dict[str, float]] = {}
    for path in ticker_files:
        if not path.exists():
            logger.warning("Ticker dosyası yok: %s", path)
            continue
        label = path.stem.replace("tickers_", "")
        data = _load_and_enrich_data(path, period, breakout_lookback, strategy_mode)
        if not data:
            continue
        s = run_simple_strategy_backtest(
            data,
            holding_days=holding_days,
            stop_loss=stop_loss,
            strategy_mode=strategy_mode,
            exit_mode=exit_mode,
            volume_spike_multiplier=volume_spike_multiplier,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        results[label] = _summary_to_dict(s)
    return results


# --- Layer 5: Regime contribution ---

def _run_regime_layer(
    data_by_ticker: Dict[str, pd.DataFrame],
    holding_days: int,
    stop_loss: float,
    exit_mode: Optional[str],
    volume_spike_multiplier: Optional[float],
    atr_period: int,
    atr_multiplier: float,
    exit_lookback: int,
    take_profit_pct: Optional[float],
    data_with_spy: Optional[Dict[str, pd.DataFrame]] = None,
    data_with_smh: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Rejim filtreli strateji modları: unfiltered vs SPY>SMA200 / SMH>SMA50.
    data_with_spy / data_with_smh verilirse o veri üzerinde rejim modları çalıştırılır.
    """
    results: Dict[str, Dict[str, float]] = {}

    unfiltered = run_simple_strategy_backtest(
        data_by_ticker,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode="breakout_volume_momentum_exit",
        exit_mode=exit_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        atr_period=atr_period,
        atr_multiplier=atr_multiplier,
        exit_lookback=exit_lookback,
        take_profit_pct=take_profit_pct,
    )
    results["unfiltered"] = _summary_to_dict(unfiltered)

    if data_with_spy and "breakout_volume_momentum_exit_spy200" in VALID_STRATEGY_MODES:
        spy200 = run_simple_strategy_backtest(
            data_with_spy,
            holding_days=holding_days,
            stop_loss=stop_loss,
            strategy_mode="breakout_volume_momentum_exit_spy200",
            exit_mode=exit_mode,
            volume_spike_multiplier=volume_spike_multiplier,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        results["spy_above_sma200"] = _summary_to_dict(spy200)

    if data_with_smh and "breakout_volume_momentum_exit_smh50" in VALID_STRATEGY_MODES:
        smh50 = run_simple_strategy_backtest(
            data_with_smh,
            holding_days=holding_days,
            stop_loss=stop_loss,
            strategy_mode="breakout_volume_momentum_exit_smh50",
            exit_mode=exit_mode,
            volume_spike_multiplier=volume_spike_multiplier,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        results["smh_above_sma50"] = _summary_to_dict(smh50)

    return results


# --- Marginal contributions & CSV ---

def compute_marginal_contributions(
    entry_results: Dict[str, Dict[str, float]],
    exit_results: Dict[str, Dict[str, float]],
    portfolio_results: Dict[str, Dict[str, float]],
    universe_results: Dict[str, Dict[str, float]],
    regime_results: Dict[str, Dict[str, float]],
    baseline_cumulative: float,
    primary_universe_label: str,
    baseline_exit_mode: str,
) -> Dict[str, float]:
    """Katmanlara göre marjinal katkıları hesaplar."""
    out: Dict[str, float] = {}

    # Entry: baseline - random_entry (rastgele giriş kontrolü)
    random_cum = entry_results.get("random_entry", {}).get("cumulative_return", 0.0)
    out["entry_contribution"] = baseline_cumulative - random_cum

    # Exit: en iyi exit - baseline exit (baseline zaten bir exit kullanıyor; diğer exit'larla karşılaştır)
    exit_cums = [v.get("cumulative_return", 0.0) for v in exit_results.values()]
    best_exit_cum = max(exit_cums) if exit_cums else baseline_cumulative
    baseline_exit_cum = exit_results.get(baseline_exit_mode, {}).get("cumulative_return", baseline_cumulative)
    out["exit_contribution"] = best_exit_cum - baseline_exit_cum

    # Portfolio: portföy (max_positions=3) - tek pozisyon
    single_cum = portfolio_results.get("single_position", {}).get("cumulative_return", 0.0)
    pf3_cum = portfolio_results.get("max_positions_3", {}).get("cumulative_return", single_cum)
    out["portfolio_contribution"] = pf3_cum - single_cum

    # Universe: birincil evren - geniş piyasa (universe_results içinde primary vs tickers.txt vb.)
    primary_cum = universe_results.get(primary_universe_label, {}).get("cumulative_return", baseline_cumulative)
    other_labels = [k for k in universe_results if k != primary_universe_label]
    broad_cum = (
        max(universe_results[k].get("cumulative_return", 0.0) for k in other_labels)
        if other_labels else primary_cum
    )
    out["universe_contribution"] = primary_cum - broad_cum

    # Regime: filtrelenmiş - filtresiz
    unfiltered_cum = regime_results.get("unfiltered", {}).get("cumulative_return", 0.0)
    filtered_cums = [
        regime_results[k].get("cumulative_return", 0.0)
        for k in regime_results if k != "unfiltered"
    ]
    best_filtered = max(filtered_cums) if filtered_cums else unfiltered_cum
    out["regime_contribution"] = best_filtered - unfiltered_cum

    return out


def run_edge_decomposition(
    ticker_file: str | Path,
    period: str,
    strategy_mode: str,
    exit_mode: Optional[str],
    holding_days: int,
    stop_loss: float,
    breakout_lookback: int = 20,
    volume_spike_multiplier: Optional[float] = None,
    atr_period: Optional[int] = None,
    atr_multiplier: Optional[float] = None,
    exit_lookback: Optional[int] = None,
    take_profit_pct: Optional[float] = None,
    random_n_simulations: int = 30,
    universe_ticker_files: Optional[List[str | Path]] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Tüm katmanları çalıştırır, marjinal katkıları hesaplar ve tek satırlık özet DataFrame döndürür.
    """
    atr_p = atr_period if atr_period is not None else EXIT_SETTINGS.atr_period
    atr_m = atr_multiplier if atr_multiplier is not None else EXIT_SETTINGS.atr_multiplier
    exit_lb = exit_lookback if exit_lookback is not None else EXIT_SETTINGS.exit_lookback
    tp_pct = take_profit_pct if take_profit_pct is not None else EXIT_SETTINGS.take_profit_pct

    data_by_ticker = _load_and_enrich_data(
        ticker_file, period, breakout_lookback, strategy_mode
    )
    if not data_by_ticker:
        logger.warning("Veri yüklenemedi.")
        return pd.DataFrame()

    primary_label = Path(ticker_file).stem.replace("tickers_", "")

    entry_results = _run_entry_layer(
        data_by_ticker, holding_days, stop_loss, exit_mode, strategy_mode,
        volume_spike_multiplier, atr_p, atr_m, exit_lb, tp_pct,
        random_n_simulations, seed,
    )
    exit_results = _run_exit_layer(
        data_by_ticker, holding_days, stop_loss, strategy_mode,
        volume_spike_multiplier, atr_p, atr_m, exit_lb, tp_pct,
    )
    portfolio_results = _run_portfolio_layer(
        data_by_ticker, holding_days, stop_loss, strategy_mode, exit_mode,
        volume_spike_multiplier, atr_p, atr_m, exit_lb, tp_pct,
    )
    universe_files = universe_ticker_files or []
    universe_paths = [Path(f) for f in universe_files]
    if not universe_paths and primary_label:
        universe_paths = [Path(ticker_file)]
    universe_results = _run_universe_layer(
        universe_paths, period, breakout_lookback, strategy_mode,
        holding_days, stop_loss, exit_mode, volume_spike_multiplier,
        atr_p, atr_m, exit_lb, tp_pct,
    )
    if not universe_results and entry_results.get("baseline"):
        universe_results = {primary_label: entry_results["baseline"]}

    data_with_spy = None
    data_with_smh = None
    if "breakout_volume_momentum_exit_spy200" in VALID_STRATEGY_MODES and "spy200" not in (strategy_mode or "").lower():
        data_with_spy = _load_and_enrich_data(
            ticker_file, period, breakout_lookback, "breakout_volume_momentum_exit_spy200"
        )
    if "breakout_volume_momentum_exit_smh50" in VALID_STRATEGY_MODES and "smh50" not in (strategy_mode or "").lower():
        data_with_smh = _load_and_enrich_data(
            ticker_file, period, breakout_lookback, "breakout_volume_momentum_exit_smh50"
        )
    regime_results = _run_regime_layer(
        data_by_ticker, holding_days, stop_loss, exit_mode,
        volume_spike_multiplier, atr_p, atr_m, exit_lb, tp_pct,
        data_with_spy=data_with_spy,
        data_with_smh=data_with_smh,
    )

    baseline = entry_results.get("baseline", {})
    baseline_cum = baseline.get("cumulative_return", 0.0)
    baseline_exit = (exit_mode or "momentum_sma20").strip().lower()

    marginal = compute_marginal_contributions(
        entry_results, exit_results, portfolio_results, universe_results, regime_results,
        baseline_cum, primary_label, baseline_exit,
    )

    spy_return = compute_spy_benchmark_return(period)
    spy_return = spy_return if spy_return is not None else 0.0
    baseline_excess = baseline_cum - spy_return

    row: Dict[str, Any] = {
        "strategy_name": f"{strategy_mode}_{exit_mode or 'default'}",
        "ticker_file": str(ticker_file),
        "period": period,
        "strategy_mode": strategy_mode,
        "exit_mode": exit_mode or "",
        "holding_days": holding_days,
        "stop_loss": stop_loss,
        "baseline_return": baseline_cum,
        "baseline_excess_vs_benchmark": baseline_excess,
        "baseline_drawdown": baseline.get("max_drawdown"),
        "baseline_trade_count": baseline.get("total_trades"),
        "baseline_win_rate": baseline.get("win_rate"),
        "benchmark_return": spy_return,
        "entry_contribution": marginal["entry_contribution"],
        "exit_contribution": marginal["exit_contribution"],
        "portfolio_contribution": marginal["portfolio_contribution"],
        "universe_contribution": marginal["universe_contribution"],
        "regime_contribution": marginal["regime_contribution"],
        "random_entry_return": entry_results.get("random_entry", {}).get("cumulative_return"),
        "best_exit_return": max(v.get("cumulative_return", 0.0) for v in exit_results.values()) if exit_results else 0.0,
        "single_position_return": portfolio_results.get("single_position", {}).get("cumulative_return"),
        "max_positions_3_return": portfolio_results.get("max_positions_3", {}).get("cumulative_return"),
    }
    return pd.DataFrame([row])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Edge decomposition: giriş, çıkış, portföy, evren ve rejim katkılarını hesaplar."
    )
    parser.add_argument("--ticker-file", type=str, required=True, help="Birincil ticker listesi")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--strategy-mode", type=str, default="breakout_volume_momentum_exit")
    parser.add_argument("--exit-mode", type=str, default="momentum_sma20")
    parser.add_argument("--holding-days", type=int, default=7)
    parser.add_argument("--stop-loss", type=float, default=0.06)
    parser.add_argument("--output", type=str, default="outputs/edge_decomposition_results.csv")
    parser.add_argument("--breakout-lookback", type=int, default=20)
    parser.add_argument("--random-simulations", type=int, default=30)
    parser.add_argument("--universe-files", type=str, nargs="*",
                        help="Ek evren ticker dosyaları (örn. data/tickers_tech.txt)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    exit_mode = args.exit_mode.strip() if args.exit_mode else None
    if exit_mode and exit_mode.lower() not in VALID_EXIT_MODES:
        exit_mode = "momentum_sma20"

    df = run_edge_decomposition(
        ticker_file=args.ticker_file,
        period=args.period,
        strategy_mode=args.strategy_mode,
        exit_mode=exit_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        breakout_lookback=args.breakout_lookback,
        random_n_simulations=args.random_simulations,
        universe_ticker_files=args.universe_files or None,
        seed=args.seed,
    )

    if df.empty:
        logger.error("Sonuç üretilemedi.")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Edge decomposition sonuçları: %s", out_path)


if __name__ == "__main__":
    main()
