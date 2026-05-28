# -*- coding: utf-8 -*-
"""
Leave-One-Ticker-Out (LOTO) robustness araştırma modülü.

Stratejinin performansının tek veya birkaç hisseye aşırı bağımlı olup olmadığını
test eder: Her ticker sırayla çıkarılarak backtest tekrarlanır.
Mevcut backtest, sinyal ve exit mantığına dokunulmaz; sadece veri evreni daraltılır.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .backtest import run_simple_strategy_backtest
from .data_pipeline.market_data_store import (
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .experiment_runner import (
    _enrich_data_with_smh_cycle,
    _enrich_data_with_smh_sma50,
    _enrich_data_with_spy_sma200,
)
from .indicators import enrich_with_indicators
from .main import compute_spy_benchmark_return
from .utils import read_tickers_file, setup_logging
from config.settings import BACKTEST_SETTINGS, DATA_SETTINGS, EXIT_SETTINGS

logger = logging.getLogger(__name__)


def _load_and_enrich_data_for_tickers(
    tickers: List[str],
    period: str,
    breakout_lookback: int,
    strategy_mode: str,
    universe: str = "nasdaq100",
) -> Dict[str, pd.DataFrame]:
    """
    Verilen ticker listesi için veriyi data store'dan yükler ve strateji moduna göre zenginleştirir.
    """
    if not tickers:
        return {}

    start_date, end_date = period_to_date_range(period)
    raw = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)
    data_with_indicators: Dict[str, pd.DataFrame] = {}
    for ticker, df in raw.items():
        if df is None or df.empty:
            continue
        data_with_indicators[ticker] = enrich_with_indicators(
            _dataframe_to_datetime_index(df),
            breakout_lookback=breakout_lookback,
        )

    mode = (strategy_mode or "").strip().lower()
    if data_with_indicators and mode in (
        "breakout_volume_semis_cycle",
        "breakout_volume_momentum_exit_semis_cycle",
    ):
        _enrich_data_with_smh_cycle(data_with_indicators, period, provider=None)
    if data_with_indicators and mode == "breakout_volume_momentum_exit_smh50":
        _enrich_data_with_smh_sma50(data_with_indicators, period, provider=None)
    if data_with_indicators and mode == "breakout_volume_momentum_exit_spy200":
        _enrich_data_with_spy_sma200(data_with_indicators, period, provider=None)

    return data_with_indicators


def run_leave_one_ticker_out(
    ticker_file: str | Path,
    period: str = "5y",
    strategy_mode: str = "breakout_volume_momentum_exit",
    holding_days: int = 20,
    stop_loss: float = 0.06,
    exit_mode: Optional[str] = "n_day_low_exit",
    exit_lookback: Optional[int] = 20,
    breakout_lookback: Optional[int] = None,
    volume_spike_multiplier: Optional[float] = None,
    atr_period: Optional[int] = None,
    atr_multiplier: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    output_path: str | Path = "outputs/leave_one_ticker_out_results.csv",
) -> pd.DataFrame:
    """
    Tüm ticker'ları okuyup önce baseline (hiçbiri çıkarılmadan) backtest çalıştırır,
    sonra her ticker için o ticker hariç backtest çalıştırır. Sonuçları CSV'ye yazar.
    """
    ticker_file = Path(ticker_file)
    if not ticker_file.exists():
        raise FileNotFoundError(f"Ticker dosyası bulunamadı: {ticker_file}")

    all_tickers = read_tickers_file(ticker_file)
    if not all_tickers:
        logger.warning("Ticker dosyası boş: %s", ticker_file)
        return pd.DataFrame()

    b_lookback = breakout_lookback if breakout_lookback is not None else DATA_SETTINGS.breakout_lookback
    v_mult = volume_spike_multiplier if volume_spike_multiplier is not None else DATA_SETTINGS.volume_spike_multiplier
    atr_p = atr_period if atr_period is not None else EXIT_SETTINGS.atr_period
    atr_m = atr_multiplier if atr_multiplier is not None else EXIT_SETTINGS.atr_multiplier
    tp_pct = take_profit_pct if take_profit_pct is not None else EXIT_SETTINGS.take_profit_pct

    universe = "nasdaq100" if "nasdaq100" in str(ticker_file).lower() else "sp500" if "sp500" in str(ticker_file).lower() else "nasdaq100"
    spy_return: Optional[float] = None

    rows: List[Dict[str, object]] = []

    # 1) Baseline: tüm ticker'larla
    logger.info("LOTO baseline çalıştırılıyor (tüm ticker'lar)...")
    data_baseline = _load_and_enrich_data_for_tickers(
        all_tickers, period, b_lookback, strategy_mode, universe=universe
    )
    if not data_baseline:
        logger.warning("Baseline için geçerli veri yok.")
        return pd.DataFrame()

    summary_baseline = run_simple_strategy_backtest(
        data_baseline,
        trade_log_path=None,
        strategy_mode=strategy_mode,
        holding_days=holding_days,
        stop_loss=stop_loss,
        volume_spike_multiplier=v_mult,
        exit_mode=exit_mode,
        atr_period=atr_p,
        atr_multiplier=atr_m,
        exit_lookback=exit_lookback,
        take_profit_pct=tp_pct,
    )
    if spy_return is None:
        spy_return = compute_spy_benchmark_return(period)
    spy_val = float(spy_return) if spy_return is not None else float("nan")
    excess_baseline = summary_baseline.cumulative_return - spy_val

    rows.append({
        "excluded_ticker": "NONE",
        "remaining_tickers": ",".join(sorted(data_baseline.keys())),
        "remaining_count": len(data_baseline),
        "total_trades": summary_baseline.total_trades,
        "win_rate": summary_baseline.win_rate,
        "cumulative_return": summary_baseline.cumulative_return,
        "max_drawdown": summary_baseline.max_drawdown,
        "spy_return": spy_val,
        "excess_vs_spy": excess_baseline,
        "performance_drop_vs_baseline": 0.0,
    })

    # 2) Her ticker için LOTO run
    for excluded in all_tickers:
        tickers_without = [t for t in all_tickers if t != excluded]
        if not tickers_without:
            continue
        logger.info("LOTO run: %s hariç (%d ticker)", excluded, len(tickers_without))
        data = _load_and_enrich_data_for_tickers(
            tickers_without, period, b_lookback, strategy_mode, universe=universe
        )
        if not data:
            logger.warning("LOTO %s hariç: geçerli veri yok, atlanıyor.", excluded)
            continue

        summary = run_simple_strategy_backtest(
            data,
            trade_log_path=None,
            strategy_mode=strategy_mode,
            holding_days=holding_days,
            stop_loss=stop_loss,
            volume_spike_multiplier=v_mult,
            exit_mode=exit_mode,
            atr_period=atr_p,
            atr_multiplier=atr_m,
            exit_lookback=exit_lookback,
            take_profit_pct=tp_pct,
        )
        excess = summary.cumulative_return - spy_val
        performance_drop = excess_baseline - excess

        rows.append({
            "excluded_ticker": excluded,
            "remaining_tickers": ",".join(sorted(data.keys())),
            "remaining_count": len(data),
            "total_trades": summary.total_trades,
            "win_rate": summary.win_rate,
            "cumulative_return": summary.cumulative_return,
            "max_drawdown": summary.max_drawdown,
            "spy_return": spy_val,
            "excess_vs_spy": excess,
            "performance_drop_vs_baseline": performance_drop,
        })

    df = pd.DataFrame(rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("LOTO sonuçları kaydedildi: %s (%d satır)", out, len(df))
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leave-One-Ticker-Out (LOTO) robustness testi: her hisse sırayla çıkarılarak performans test edilir.",
    )
    parser.add_argument(
        "--ticker-file",
        type=str,
        default="data/tickers_semiconductors.txt",
        help="Ticker listesi dosyası.",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="5y",
        help="yfinance period (örn. 5y, 1y).",
    )
    parser.add_argument(
        "--strategy-mode",
        type=str,
        default="breakout_volume_momentum_exit",
        help="Strateji giriş modu.",
    )
    parser.add_argument(
        "--holding-days",
        type=int,
        default=20,
        help="Maksimum elde tutma süresi (gün).",
    )
    parser.add_argument(
        "--stop-loss",
        type=float,
        default=0.06,
        help="Stop-loss oranı (örn. 0.06 = %%6).",
    )
    parser.add_argument(
        "--exit-mode",
        type=str,
        default="n_day_low_exit",
        help="Çıkış modu.",
    )
    parser.add_argument(
        "--exit-lookback",
        type=int,
        default=20,
        help="n_day_low_exit için lookback gün sayısı.",
    )
    parser.add_argument(
        "--breakout-lookback",
        type=int,
        default=None,
        help="Kırılma lookback günü (varsayılan: config).",
    )
    parser.add_argument(
        "--volume-spike-multiplier",
        type=float,
        default=None,
        help="Volume spike çarpanı (varsayılan: config).",
    )
    parser.add_argument(
        "--atr-period",
        type=int,
        default=None,
        help="ATR periyodu (atr_trailing için).",
    )
    parser.add_argument(
        "--atr-multiplier",
        type=float,
        default=None,
        help="ATR çarpanı (atr_trailing için).",
    )
    parser.add_argument(
        "--take-profit-pct",
        type=float,
        default=None,
        help="take_profit_stop_loss için hedef getiri oranı.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/leave_one_ticker_out_results.csv",
        help="Sonuç CSV dosyası.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_leave_one_ticker_out(
        ticker_file=args.ticker_file,
        period=args.period,
        strategy_mode=args.strategy_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        exit_mode=args.exit_mode,
        exit_lookback=args.exit_lookback,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        atr_period=args.atr_period,
        atr_multiplier=args.atr_multiplier,
        take_profit_pct=args.take_profit_pct,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
