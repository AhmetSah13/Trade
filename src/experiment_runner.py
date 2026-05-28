from __future__ import annotations

"""
Basit deney (experiment) koşucusu.
Aynı stratejiyi birden fazla ticker evveni ve period üzerinde çalıştırıp
özet metrikleri tek bir CSV'de toplamak için kullanılır.
"""

import argparse
import logging
import datetime
import json
import platform
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import math
import pandas as pd

from .backtest import run_simple_strategy_backtest
from .data_provider import YFinanceDataProvider
from .data_pipeline.market_data_store import (
    load_benchmark_tickers_from_store,
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .indicators import enrich_with_indicators, calculate_sma
from .main import compute_spy_benchmark_return, compute_spy_benchmark_return_for_walk_forward
from .scanner import TickerScanResult, evaluate_signals_for_dataframe
from .utils import load_ticker_categories, read_tickers_file, setup_logging
from config.settings import BACKTEST_SETTINGS, DATA_SETTINGS


logger = logging.getLogger(__name__)

SMH_SMA200_WINDOW = 200
SMH_SMA50_WINDOW = 50
SPY_SMA200_WINDOW = 200
SPY_SMA50_WINDOW = 50
SPY_RET_20_TRADING_DAYS = 20


def _enrich_data_with_smh_cycle(
    data_with_indicators: Dict[str, pd.DataFrame],
    period: str,
    provider: Optional[YFinanceDataProvider] = None,
) -> None:
    """
    breakout_volume_semis_cycle ve breakout_volume_momentum_exit_semis_cycle modları için
    her ticker DataFrame'ine semis_cycle_bull ekler.
    SMH > SMH_SMA200 = sektör genişleme rejimi; sadece o günlerde girişe izin verilir.
    data_with_indicators yerinde güncellenir.
    provider None ise SMH verisi data store (benchmarks) üzerinden yüklenir.
    """
    if provider is not None:
        smh_results = provider.get_data(["SMH"], period=period)
        smh_result = smh_results.get("SMH")
        smh_df = smh_result.data.copy() if smh_result and smh_result.data is not None else None
    else:
        bench = load_benchmark_tickers_from_store(["SMH"], period=period)
        smh_df = bench.get("SMH")
    if smh_df is None or smh_df.empty or "Close" not in smh_df.columns:
        logger.warning("SMH verisi alınamadı; semis_cycle_bull kolonu eklenmedi.")
        return
    smh_df = smh_df.copy()
    smh_df["SMA200"] = calculate_sma(smh_df["Close"], SMH_SMA200_WINDOW)

    for ticker, df in data_with_indicators.items():
        if df.empty or "Close" not in df.columns:
            continue
        smh_aligned = smh_df.reindex(df.index).sort_index().ffill().bfill()
        if smh_aligned["Close"].isna().all():
            continue
        df["semis_cycle_bull"] = smh_aligned["Close"] > smh_aligned["SMA200"]


def _enrich_data_with_smh_sma50(
    data_with_indicators: Dict[str, pd.DataFrame],
    period: str,
    provider: Optional[YFinanceDataProvider] = None,
) -> None:
    """
    breakout_volume_momentum_exit_smh50 modu için her ticker DataFrame'ine smh_above_sma50 ekler.
    SMH > SMA50 = sektör kısa vadeli yukarı rejimi.
    data_with_indicators yerinde güncellenir.
    provider None ise SMH verisi data store (benchmarks) üzerinden yüklenir.
    """
    if provider is not None:
        smh_results = provider.get_data(["SMH"], period=period)
        smh_result = smh_results.get("SMH")
        smh_df = smh_result.data.copy() if smh_result and smh_result.data is not None else None
    else:
        bench = load_benchmark_tickers_from_store(["SMH"], period=period)
        smh_df = bench.get("SMH")
    if smh_df is None or smh_df.empty or "Close" not in smh_df.columns:
        logger.warning("SMH verisi alınamadı; smh_above_sma50 kolonu eklenmedi.")
        return
    smh_df = smh_df.copy()
    smh_df["SMA50"] = calculate_sma(smh_df["Close"], SMH_SMA50_WINDOW)
    for ticker, df in data_with_indicators.items():
        if df.empty or "Close" not in df.columns:
            continue
        smh_aligned = smh_df.reindex(df.index).sort_index().ffill().bfill()
        if smh_aligned["Close"].isna().all():
            continue
        df["smh_above_sma50"] = smh_aligned["Close"] > smh_aligned["SMA50"]


def _enrich_data_with_spy_sma200(
    data_with_indicators: Dict[str, pd.DataFrame],
    period: str,
    provider: Optional[YFinanceDataProvider] = None,
) -> None:
    """
    breakout_volume_momentum_exit_spy200 modu için her ticker DataFrame'ine spy_above_sma200 ekler.
    SPY > SMA200 = genel piyasa uptrend rejimi.
    data_with_indicators yerinde güncellenir.
    provider None ise SPY verisi data store (benchmarks) üzerinden yüklenir.
    """
    if provider is not None:
        spy_results = provider.get_data(["SPY"], period=period)
        spy_result = spy_results.get("SPY")
        spy_df = spy_result.data.copy() if spy_result and spy_result.data is not None else None
    else:
        bench = load_benchmark_tickers_from_store(["SPY"], period=period)
        spy_df = bench.get("SPY")
    if spy_df is None or spy_df.empty or "Close" not in spy_df.columns:
        logger.warning("SPY verisi alınamadı; spy_above_sma200 kolonu eklenmedi.")
        return
    spy_df = spy_df.copy()
    spy_df["SMA200"] = calculate_sma(spy_df["Close"], SPY_SMA200_WINDOW)
    for ticker, df in data_with_indicators.items():
        if df.empty or "Close" not in df.columns:
            continue
        spy_aligned = spy_df.reindex(df.index).sort_index().ffill().bfill()
        if spy_aligned["Close"].isna().all():
            continue
        df["spy_above_sma200"] = spy_aligned["Close"] > spy_aligned["SMA200"]


def _enrich_data_with_alpha_pead_v1_regime(
    data_with_indicators: Dict[str, pd.DataFrame],
    period: str,
    provider: Optional[YFinanceDataProvider] = None,
) -> None:
    """
    alpha_pead_v1: SPY kapanışı > SPY SMA(50) ve SPY 20 iş günü getirisi > 0.
    Her ticker satırına pead_spy_regime_ok yazar.
    """
    if provider is not None:
        spy_results = provider.get_data(["SPY"], period=period)
        spy_result = spy_results.get("SPY")
        spy_df = spy_result.data.copy() if spy_result and spy_result.data is not None else None
    else:
        bench = load_benchmark_tickers_from_store(["SPY"], period=period)
        spy_df = bench.get("SPY")
    if spy_df is None or spy_df.empty or "Close" not in spy_df.columns:
        logger.warning("SPY verisi alınamadı; alpha_pead_v1 pead_spy_regime_ok=False.")
        for _, df in data_with_indicators.items():
            if df.empty or "Close" not in df.columns:
                continue
            df["pead_spy_regime_ok"] = False
        return
    spy_df = spy_df.copy()
    spy_df["SMA50"] = calculate_sma(spy_df["Close"], SPY_SMA50_WINDOW)
    spy_df["ret_20d"] = spy_df["Close"] / spy_df["Close"].shift(SPY_RET_20_TRADING_DAYS) - 1.0
    for _, df in data_with_indicators.items():
        if df.empty or "Close" not in df.columns:
            continue
        spy_aligned = spy_df.reindex(df.index).sort_index().ffill().bfill()
        if spy_aligned["Close"].isna().all():
            df["pead_spy_regime_ok"] = False
            continue
        regime = (spy_aligned["Close"] > spy_aligned["SMA50"]) & (spy_aligned["ret_20d"] > 0)
        df["pead_spy_regime_ok"] = regime.fillna(False)


def _enrich_data_with_alpha_v1_filters(
    data_with_indicators: Dict[str, pd.DataFrame],
    period: str,
    provider: Optional[YFinanceDataProvider] = None,
) -> None:
    """
    breakout_volume_momentum_exit_alpha_v1: tek giriş katmanı (walk-forward / backtest ile uyumlu).

    - market_spy_above_sma50: SPY kapanışı > SPY SMA(50) (piyasa trend rejimi).
    - vol_tradeable: Vol20 çok düşük değil (ölü piyasa yok) ve medyana göre aşırı sıçrama yok.
    - rs_score / alpha_quality_pass: 6 aylık getiri SPY üstü ve RS skoru eşik üstü.
    """
    if provider is not None:
        spy_results = provider.get_data(["SPY"], period=period)
        spy_result = spy_results.get("SPY")
        spy_df = spy_result.data.copy() if spy_result and spy_result.data is not None else None
    else:
        bench = load_benchmark_tickers_from_store(["SPY"], period=period)
        spy_df = bench.get("SPY")
    if spy_df is None or spy_df.empty or "Close" not in spy_df.columns:
        logger.warning("SPY verisi alınamadı; alpha_v1 tüm filtreler kapalı (giriş yok).")
        for _, df in data_with_indicators.items():
            if df.empty or "Close" not in df.columns:
                continue
            df["market_spy_above_sma50"] = False
            df["vol_tradeable"] = False
            df["alpha_quality_pass"] = False
        return
    spy_df = spy_df.copy()
    spy_df["SMA50"] = calculate_sma(spy_df["Close"], SPY_SMA50_WINDOW)
    spy_df["ret_6m"] = spy_df["Close"] / spy_df["Close"].shift(126) - 1.0

    for _, df in data_with_indicators.items():
        if df.empty or "Close" not in df.columns:
            continue
        spy_aligned = spy_df.reindex(df.index).sort_index().ffill().bfill()
        if spy_aligned["Close"].isna().all():
            continue
        df["market_spy_above_sma50"] = spy_aligned["Close"] > spy_aligned["SMA50"]

        ret_6m = df["Close"] / df["Close"].shift(126) - 1.0
        spy_ret_6m = spy_aligned["ret_6m"]
        rs_6m_vs_spy = ret_6m - spy_ret_6m
        rs = rs_6m_vs_spy.clip(lower=-0.10, upper=0.10) / 0.20 + 0.5
        df["rs_score"] = rs.clip(lower=0.0, upper=1.0).fillna(0.5)
        df["alpha_quality_pass"] = (
            ret_6m.notna()
            & spy_ret_6m.notna()
            & (ret_6m > spy_ret_6m)
            & (df["rs_score"] >= 0.52)
        ).fillna(False)

        vol20 = df.get("Vol20")
        med = df.get("Vol20Median60")
        if vol20 is None or med is None:
            df["vol_tradeable"] = False
        else:
            floor_ok = vol20 >= (med * 0.35)
            cap_ok = vol20 <= (med * 4.0)
            df["vol_tradeable"] = (floor_ok & cap_ok).fillna(False)


def _format_stop_loss_suffix(stop_loss: float) -> str:
    """Stop-loss değerini deney adı soneki için kısa formata çevirir (örn. 0.05 -> s0p05)."""
    return "s" + f"{stop_loss:.2f}".replace(".", "p")


@dataclass
class ExperimentSummary:
    """Tek bir deney çalıştırmasının özet metriklerini tutar."""

    experiment_name: str
    ticker_file: str
    period: str
    total_tickers: int
    successful_downloads: int
    evaluated_tickers: int
    non_zero_score_tickers: int
    total_trades: int
    win_rate: float
    average_return: float
    cumulative_return: float
    max_drawdown: float
    spy_return: float
    excess_return_vs_spy: float
    universe_label: str
    strategy_mode: str
    run_directory: Optional[str] = None
    holding_days: int = 10
    stop_loss: float = 0.05
    breakout_lookback: Optional[int] = None
    volume_spike_multiplier: Optional[float] = None
    walk_forward_split_date: Optional[str] = None
    # Walk-forward modunda doldurulur; yoksa None
    discovery_cumulative_return: Optional[float] = None
    validation_cumulative_return: Optional[float] = None
    discovery_excess_vs_spy: Optional[float] = None
    validation_excess_vs_spy: Optional[float] = None
    discovery_total_trades: Optional[int] = None
    validation_total_trades: Optional[int] = None
    # Çıkış çerçevesi (exit_research)
    exit_mode: Optional[str] = None
    atr_period: Optional[int] = None
    atr_multiplier: Optional[float] = None
    exit_lookback: Optional[int] = None
    take_profit_pct: Optional[float] = None


def run_single_experiment(
    experiment_name: str,
    ticker_file: str,
    period: str,
    strategy_mode: str = "breakout_volume_trend",
    walk_forward: bool = False,
    holding_days: Optional[int] = None,
    stop_loss: Optional[float] = None,
    breakout_lookback: Optional[int] = None,
    volume_spike_multiplier: Optional[float] = None,
    ranking_mode: Optional[str] = None,
    exit_mode: Optional[str] = None,
    atr_period: Optional[int] = None,
    atr_multiplier: Optional[float] = None,
    exit_lookback: Optional[int] = None,
    take_profit_pct: Optional[float] = None,
    write_trade_log: bool = False,
) -> ExperimentSummary:
    """
    Verilen ticker dosyası ve period için tarama + backtest çalıştırır,
    özet metrikleri döndürür. holding_days ve stop_loss verilmezse config
    varsayılanları kullanılır. breakout_lookback ve volume_spike_multiplier
    verilirse yalnızca bu deney koşusu için geçerli olur (global config değişmez).
    """
    h_days = holding_days if holding_days is not None else BACKTEST_SETTINGS.holding_days
    s_loss = stop_loss if stop_loss is not None else BACKTEST_SETTINGS.stop_loss
    b_lookback = (
        breakout_lookback
        if breakout_lookback is not None
        else DATA_SETTINGS.breakout_lookback
    )
    v_mult = (
        volume_spike_multiplier
        if volume_spike_multiplier is not None
        else DATA_SETTINGS.volume_spike_multiplier
    )

    logger.info(
        "Deney: %s | Tickers dosyası: %s | Period: %s | holding_days=%s | stop_loss=%s | breakout_lookback=%s | volume_spike_mult=%s",
        experiment_name,
        ticker_file,
        period,
        h_days,
        s_loss,
        b_lookback,
        v_mult,
    )

    tickers = read_tickers_file(ticker_file)
    total_requested = len(tickers)

    universe = "nasdaq100" if "nasdaq100" in str(ticker_file).lower() else "sp500" if "sp500" in str(ticker_file).lower() else "nasdaq100"
    start_date, end_date = period_to_date_range(period)
    fetch_data = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)

    category_map = load_ticker_categories()

    data_with_indicators: Dict[str, pd.DataFrame] = {}
    scan_results: List[TickerScanResult] = []

    total_successful_downloads = 0

    for ticker in tickers:
        df_raw = fetch_data.get(ticker)
        if df_raw is None or df_raw.empty:
            scan_results.append(
                TickerScanResult(
                    ticker=ticker,
                    last_date=pd.NaT,
                    last_close=float("nan"),
                    sma20=None,
                    sma50=None,
                    rsi14=None,
                    avg_volume20=None,
                    signals={
                        "breakout": False,
                        "volume_spike": False,
                        "rsi_oversold": False,
                        "trend_confirmation": False,
                    },
                    score=0,
                    data_status="download_failed",
                )
            )
            continue

        total_successful_downloads += 1

        df = enrich_with_indicators(
            _dataframe_to_datetime_index(df_raw),
            breakout_lookback=b_lookback,
        )
        data_with_indicators[ticker] = df

        try:
            scan_result = evaluate_signals_for_dataframe(
                ticker,
                df,
                volume_spike_multiplier=v_mult,
                breakout_lookback=b_lookback,
            )
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception(
                "Deney sırasında ticker %s için sinyal hesaplanırken beklenmeyen hata: %s.",
                ticker,
                exc,
            )
            scan_result = TickerScanResult(
                ticker=ticker,
                last_date=pd.NaT,
                last_close=float("nan"),
                sma20=None,
                sma50=None,
                rsi14=None,
                avg_volume20=None,
                signals={
                    "breakout": False,
                    "volume_spike": False,
                    "rsi_oversold": False,
                    "trend_confirmation": False,
                },
                score=0,
                data_status="download_failed",
            )

        scan_results.append(scan_result)

    if data_with_indicators and strategy_mode in (
        "breakout_volume_semis_cycle",
        "breakout_volume_momentum_exit_semis_cycle",
    ):
        _enrich_data_with_smh_cycle(data_with_indicators, period, provider=None)
    if data_with_indicators and strategy_mode == "breakout_volume_momentum_exit_smh50":
        _enrich_data_with_smh_sma50(data_with_indicators, period, provider=None)
    if data_with_indicators and strategy_mode == "breakout_volume_momentum_exit_spy200":
        _enrich_data_with_spy_sma200(data_with_indicators, period, provider=None)

    total_with_enough_data = sum(1 for r in scan_results if r.data_status == "ok")
    total_insufficient_data = sum(1 for r in scan_results if r.data_status == "insufficient_data")
    evaluated_tickers = total_with_enough_data + total_insufficient_data
    non_zero_score_tickers = sum(
        1 for r in scan_results if r.data_status == "ok" and r.score > 0
    )

    # Backtest çalıştırılır; veri yoksa trade sayısı zaten 0 olacaktır.
    # Deney koşularında trade log dosyasını her seferinde ezmemek için export kapalı tutulur.
    discovery_cum_ret: Optional[float] = None
    validation_cum_ret: Optional[float] = None
    discovery_excess: Optional[float] = None
    validation_excess: Optional[float] = None
    discovery_trades: Optional[int] = None
    validation_trades: Optional[int] = None
    split_date: Optional[pd.Timestamp] = None

    # Her deney koşusu için run-specific çıktı klasörü.
    base_output_root = Path("outputs/experiments")
    run_dir = base_output_root / experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    trade_log_path_main: Optional[Path] = run_dir / "trade_log.csv" if write_trade_log else None

    if walk_forward and data_with_indicators:
        # 1) Her ticker için veri aralıklarını topla.
        starts: list[pd.Timestamp] = []
        ends: list[pd.Timestamp] = []
        for df in data_with_indicators.values():
            if df.empty or len(df) < 2:
                continue
            starts.append(df.index[0])
            ends.append(df.index[-1])

        if starts and ends:
            common_start = max(starts)
            common_end = min(ends)
        else:
            common_start = None
            common_end = None

        # 2) Ortak tarih aralığı içinden, birleşik tarih seti üzerinden yaklaşık %70 noktasında
        # tek bir kesim tarihi (split_date) seçilir.
        if common_start is not None and common_end is not None and common_end > common_start:
            all_dates: set[pd.Timestamp] = set()
            for df in data_with_indicators.values():
                if df.empty:
                    continue
                sub = df[(df.index >= common_start) & (df.index <= common_end)]
                all_dates.update(sub.index.to_list())

            if len(all_dates) >= 3:
                ordered_dates = sorted(all_dates)
                idx = int(len(ordered_dates) * 0.70)
                idx = max(1, min(idx, len(ordered_dates) - 1))
                split_date = ordered_dates[idx]
            else:
                logger.warning(
                    "Walk-forward için yeterli ortak tarih aralığı bulunamadı (ticker dosyası=%s, period=%s). "
                    "Bu deneyde tüm tarihsel aralık discovery olarak alınacak; validation boş kalacak.",
                    ticker_file,
                    period,
                )

        discovery_data: Dict[str, pd.DataFrame] = {}
        validation_data: Dict[str, pd.DataFrame] = {}

        if split_date is not None:
            # Keşif = split_date'ten ÖNCE, doğrulama = split_date ve SONRASI
            for tkr, df in data_with_indicators.items():
                if df.empty or len(df) < 2:
                    continue
                df_disc = df[df.index < split_date].copy()
                df_val = df[df.index >= split_date].copy()
                discovery_data[tkr] = df_disc
                validation_data[tkr] = df_val
        else:
            # Ortak kesim tarihi oluşturulamadıysa, tüm veri discovery kabul edilir.
            for tkr, df in data_with_indicators.items():
                if df.empty or len(df) < 2:
                    continue
                discovery_data[tkr] = df.copy()
                validation_data[tkr] = df.iloc[0:0].copy()

        backtest_discovery = run_simple_strategy_backtest(
            discovery_data,
            trade_log_path=str(trade_log_path_main) if trade_log_path_main is not None else None,
            strategy_mode=strategy_mode,
            holding_days=h_days,
            stop_loss=s_loss,
            volume_spike_multiplier=v_mult,
            exit_mode=exit_mode,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        backtest_validation = run_simple_strategy_backtest(
            validation_data,
            trade_log_path=None,
            strategy_mode=strategy_mode,
            holding_days=h_days,
            stop_loss=s_loss,
            volume_spike_multiplier=v_mult,
            exit_mode=exit_mode,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        discovery_cum_ret = backtest_discovery.cumulative_return
        validation_cum_ret = backtest_validation.cumulative_return
        discovery_trades = backtest_discovery.total_trades
        validation_trades = backtest_validation.total_trades

        spy_disc, spy_val = compute_spy_benchmark_return_for_walk_forward(
            period, split_date=split_date
        )
        if spy_disc is not None:
            discovery_excess = float(discovery_cum_ret - spy_disc)
        if spy_val is not None:
            validation_excess = float(validation_cum_ret - spy_val)

        backtest_summary = backtest_discovery
        spy_return = (
            spy_disc
            if spy_disc is not None
            else compute_spy_benchmark_return(period)
        )
    else:
        backtest_summary = run_simple_strategy_backtest(
            data_with_indicators,
            trade_log_path=str(trade_log_path_main) if trade_log_path_main is not None else None,
            strategy_mode=strategy_mode,
            holding_days=h_days,
            stop_loss=s_loss,
            volume_spike_multiplier=v_mult,
            exit_mode=exit_mode,
            atr_period=atr_period,
            atr_multiplier=atr_multiplier,
            exit_lookback=exit_lookback,
            take_profit_pct=take_profit_pct,
        )
        spy_return = compute_spy_benchmark_return(period)

    if spy_return is None:
        spy_ret_val = math.nan
        excess_ret = math.nan
    else:
        spy_ret_val = float(spy_return)
        excess_ret = (
            float(discovery_excess)
            if walk_forward and discovery_excess is not None
            else float(backtest_summary.cumulative_return - spy_ret_val)
        )

    universe_label = Path(ticker_file).stem

    summary = ExperimentSummary(
        experiment_name=experiment_name,
        ticker_file=ticker_file,
        period=period,
        total_tickers=total_requested,
        successful_downloads=total_successful_downloads,
        evaluated_tickers=evaluated_tickers,
        non_zero_score_tickers=non_zero_score_tickers,
        total_trades=backtest_summary.total_trades,
        win_rate=backtest_summary.win_rate,
        average_return=backtest_summary.average_return,
        cumulative_return=backtest_summary.cumulative_return,
        max_drawdown=backtest_summary.max_drawdown,
        spy_return=spy_ret_val,
        excess_return_vs_spy=excess_ret,
        universe_label=universe_label,
        strategy_mode=strategy_mode,
        run_directory=str(run_dir),
        holding_days=h_days,
        stop_loss=s_loss,
        breakout_lookback=b_lookback,
        volume_spike_multiplier=v_mult,
        walk_forward_split_date=split_date.isoformat() if split_date is not None else None,
        discovery_cumulative_return=discovery_cum_ret,
        validation_cumulative_return=validation_cum_ret,
        discovery_excess_vs_spy=discovery_excess,
        validation_excess_vs_spy=validation_excess,
        discovery_total_trades=discovery_trades,
        validation_total_trades=validation_trades,
        exit_mode=exit_mode,
        atr_period=atr_period,
        atr_multiplier=atr_multiplier,
        exit_lookback=exit_lookback,
        take_profit_pct=take_profit_pct,
    )

    # Run-specific metadata ve özet dosyaları.
    metadata = {
        "experiment_name": experiment_name,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "ticker_file": ticker_file,
        "period": period,
        "strategy_mode": strategy_mode,
        "holding_days": h_days,
        "stop_loss": s_loss,
        "breakout_lookback": b_lookback,
        "volume_spike_multiplier": v_mult,
        "exit_mode": exit_mode,
        "exit_lookback": exit_lookback,
        "atr_period": atr_period,
        "atr_multiplier": atr_multiplier,
        "take_profit_pct": take_profit_pct,
        "walk_forward": walk_forward,
        "walk_forward_split_date": split_date.isoformat() if split_date is not None else None,
        "git_commit_hash": None,
        "python_version": platform.python_version(),
        "run_directory": str(run_dir),
    }
    # Git commit hash'i doldur.
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            metadata["git_commit_hash"] = result.stdout.strip()
    except Exception:  # pylint: disable=broad-except
        pass

    metadata_path = run_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    summary_record = {
        "experiment_name": summary.experiment_name,
        "ticker_file": summary.ticker_file,
        "period": summary.period,
        "total_trades": summary.total_trades,
        "win_rate": summary.win_rate,
        "cumulative_return": summary.cumulative_return,
        "max_drawdown": summary.max_drawdown,
        "spy_return": summary.spy_return,
        "excess_return_vs_spy": summary.excess_return_vs_spy,
        "run_directory": summary.run_directory,
    }
    summary_json_path = run_dir / "summary.json"
    summary_csv_path = run_dir / "summary.csv"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_record, f, ensure_ascii=False, indent=2)
    pd.DataFrame([summary_record]).to_csv(summary_csv_path, index=False)

    # İstenirse trade_log'tan equity curve CSV üret.
    if trade_log_path_main is not None:
        equity_curve_path = run_dir / "equity_curve.csv"
        _export_equity_curve_from_trade_log(trade_log_path_main, equity_curve_path)

    logger.info("Deney özeti: %s", summary)
    return summary


def _export_equity_curve_from_trade_log(
    trade_log_path: Path,
    output_path: Path,
) -> None:
    """
    Trade log içeriğinden tarih, equity ve drawdown bilgilerini içeren
    basit bir equity curve CSV dosyası üretir.
    """
    try:
        df = pd.read_csv(trade_log_path)
    except FileNotFoundError:
        logger.warning("Equity curve için trade log bulunamadı: %s", trade_log_path)
        pd.DataFrame(columns=["date", "equity", "drawdown"]).to_csv(output_path, index=False)
        return

    if df.empty or "return_pct" not in df.columns:
        pd.DataFrame(columns=["date", "equity", "drawdown"]).to_csv(output_path, index=False)
        return

    if "exit_date" not in df.columns or "entry_date" not in df.columns:
        logger.warning("Equity curve için gerekli tarih kolonları eksik: %s", trade_log_path)
        pd.DataFrame(columns=["date", "equity", "drawdown"]).to_csv(output_path, index=False)
        return

    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    df_sorted = df.sort_values(["exit_date", "ticker"])

    equity = 1.0
    running_max = equity
    rows: List[Dict[str, object]] = []

    if df_sorted.empty:
        pd.DataFrame(columns=["date", "equity", "drawdown"]).to_csv(output_path, index=False)
        return

    first_entry = df_sorted["entry_date"].min()
    rows.append(
        {
            "date": first_entry.strftime("%Y-%m-%d"),
            "equity": equity,
            "drawdown": 0.0,
        }
    )

    for _, row in df_sorted.iterrows():
        ret = float(row["return_pct"])
        equity *= 1.0 + ret
        running_max = max(running_max, equity)
        dd = (equity - running_max) / running_max if running_max > 0 else 0.0
        exit_date = row["exit_date"]
        rows.append(
            {
                "date": exit_date.strftime("%Y-%m-%d"),
                "equity": equity,
                "drawdown": dd,
            }
        )

    pd.DataFrame(rows).to_csv(output_path, index=False)
    logger.info("Equity curve CSV olarak kaydedildi: %s", output_path)


def summaries_to_dataframe(summaries: List[ExperimentSummary]) -> pd.DataFrame:
    """ExperimentSummary listesini DataFrame'e dönüştürür."""
    records = [asdict(s) for s in summaries]
    return pd.DataFrame.from_records(records)


def parse_args() -> argparse.Namespace:
    """Deney koşucu için basit CLI argümanları."""
    parser = argparse.ArgumentParser(
        description="Birden fazla ticker dosyası ve period için tarama/backtest deneyleri çalıştır.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="baseline",
        help="Deney adı için temel etiket.",
    )
    parser.add_argument(
        "--ticker-files",
        type=str,
        nargs="+",
        required=True,
        help="Bir veya daha fazla ticker dosyası yolu.",
    )
    parser.add_argument(
        "--periods",
        type=str,
        nargs="+",
        required=True,
        help="Bir veya daha fazla yfinance period değeri (örn. 3mo 6mo 1y).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/experiments/experiments_summary.csv",
        help="Deney özetlerinin yazılacağı CSV dosyası.",
    )
    parser.add_argument(
        "--strategy-mode",
        type=str,
        default="breakout_volume_trend",
        help="Tek mod: giriş kuralı varyantı (--strategy-modes verilmediğinde kullanılır).",
    )
    parser.add_argument(
        "--strategy-modes",
        type=str,
        nargs="+",
        default=None,
        metavar="MODE",
        help="Birden fazla mod: her biri için deney çalıştırılır (örn. breakout_only breakout_and_trend). Verilirse --strategy-mode yok sayılır.",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Walk-forward modu: veriyi keşif (ilk %%70) ve doğrulama (son %%30) olarak bölüp iki backtest çalıştırır; overfitting tespiti için.",
    )
    parser.add_argument(
        "--holding-days-list",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="Parametre taraması: birden fazla holding_days değeri (örn. 3 5 7 10). Verilmezse config varsayılanı kullanılır.",
    )
    parser.add_argument(
        "--stop-loss-list",
        type=float,
        nargs="+",
        default=None,
        metavar="P",
        help="Parametre taraması: birden fazla stop_loss değeri (örn. 0.03 0.05 0.08). Verilmezse config varsayılanı kullanılır.",
    )

    # Çıkış stratejisi parametreleri (tek değerler; grid için senaryo motoru tercih edilir).
    parser.add_argument(
        "--exit-mode",
        type=str,
        default=None,
        help="Çıkış modu (örn. momentum_sma20, time_exit, atr_trailing, n_day_low_exit, take_profit_stop_loss). Verilmezse strategy_mode'a bağlı legacy çıkış kullanılır.",
    )
    parser.add_argument(
        "--atr-period",
        type=int,
        default=None,
        help="ATR periyodu (atr_trailing için, varsayılan 14).",
    )
    parser.add_argument(
        "--atr-multiplier",
        type=float,
        default=None,
        help="ATR çarpanı (atr_trailing için, örn. 2.0 veya 3.0).",
    )
    parser.add_argument(
        "--exit-lookback",
        type=int,
        default=None,
        help="n_day_low_exit için N-gün low lookback değeri (örn. 5 veya 10).",
    )
    parser.add_argument(
        "--take-profit-pct",
        type=float,
        default=None,
        help="take_profit_stop_loss modu için hedef getiri oranı (örn. 0.08 = %%8).",
    )

    parser.add_argument(
        "--write-trade-log",
        action="store_true",
        help="Her deney koşusu için run klasörüne trade_log.csv ve equity_curve.csv yaz.",
    )

    return parser.parse_args()


def main() -> None:
    """CLI giriş noktası."""
    setup_logging()
    args = parse_args()

    if args.strategy_modes is not None and len(args.strategy_modes) > 0:
        strategy_modes = list(args.strategy_modes)
    else:
        strategy_modes = [args.strategy_mode]

    if args.holding_days_list is not None and len(args.holding_days_list) > 0:
        holding_days_list = list(args.holding_days_list)
    else:
        holding_days_list = [BACKTEST_SETTINGS.holding_days]

    if args.stop_loss_list is not None and len(args.stop_loss_list) > 0:
        stop_loss_list = list(args.stop_loss_list)
    else:
        stop_loss_list = [BACKTEST_SETTINGS.stop_loss]

    summaries: List[ExperimentSummary] = []

    for ticker_file in args.ticker_files:
        for period in args.periods:
            for strategy_mode in strategy_modes:
                for h_days in holding_days_list:
                    for s_loss in stop_loss_list:
                        suffix = f"_h{h_days}_{_format_stop_loss_suffix(s_loss)}"
                        exp_name = f"{args.experiment_name}_{Path(ticker_file).stem}_{period}_{strategy_mode}{suffix}"
                        summary = run_single_experiment(
                            exp_name,
                            ticker_file,
                            period,
                            strategy_mode=strategy_mode,
                            walk_forward=args.walk_forward,
                            holding_days=h_days,
                            stop_loss=s_loss,
                            breakout_lookback=None,
                            volume_spike_multiplier=None,
                            ranking_mode=None,
                            exit_mode=args.exit_mode,
                            atr_period=args.atr_period,
                            atr_multiplier=args.atr_multiplier,
                            exit_lookback=args.exit_lookback,
                            take_profit_pct=args.take_profit_pct,
                            write_trade_log=args.write_trade_log,
                        )
                        summaries.append(summary)

    if not summaries:
        logger.warning("Herhangi bir deney özeti üretilemedi.")
        return

    df = summaries_to_dataframe(summaries)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Toplam %d deney özeti CSV olarak kaydedildi: %s", len(summaries), output_path)


if __name__ == "__main__":
    main()

