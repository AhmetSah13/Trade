from __future__ import annotations

"""
Basit ve dürüst bir geriye dönük test (backtest) modülü.
Tek bir strateji için, look-ahead bias olmadan işlem simülasyonu yapar.
"""

from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import logging

import numpy as np
import pandas as pd

from config.settings import BACKTEST_SETTINGS, EXIT_SETTINGS, VALID_EXIT_MODES, VALID_STRATEGY_MODES
from .exit_rules import (
    check_protective_stop_loss,
    check_protective_take_profit,
    evaluate_discretionary_exit,
)
from .scoring import compute_ranking_score, score_signals
from .signals import (
    compute_pead_v1_score_from_row,
    compute_raw_signals_from_row,
    count_pead_v1_signals_in_data,
    entry_condition_met,
)
from .execution_policy import get_research_entry_model


logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """Tek bir işlemi temsil eder."""

    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price_raw: float
    entry_price_effective: float
    exit_price_raw: float
    exit_price_effective: float
    exit_reason: str
    return_pct: float
    max_drawdown_pct: float
    breakout: bool
    volume_spike: bool
    trend_confirmation: bool
    score_at_entry: int
    strategy_mode: str
    ranking_score: float  # Sıralama için (portföy / aynı gün rakip sinyaller)
    pead_score_at_entry: Optional[float] = None  # alpha_pead_v1 giriş skoru (varsa)


@dataclass
class BacktestSummary:
    """Toplam geriye dönük test sonuç özetini temsil eder."""

    total_trades: int
    win_rate: float
    average_return: float
    max_drawdown: float
    cumulative_return: float


def _compute_trade_drawdown(prices: pd.Series) -> float:
    """
    Tek bir trade süresince yaşanan maksimum gerilemeyi (drawdown) hesaplar.
    """
    if prices.empty:
        return 0.0

    running_max = prices.cummax()
    drawdowns = (prices - running_max) / running_max
    return float(drawdowns.min())


def simulate_exit_from_entry(
    df: pd.DataFrame,
    entry_index: int,
    holding_days: int,
    stop_loss: float,
    commission: float,
    slippage_pct: float,
    exit_mode: Optional[str] = None,
    strategy_mode: str = "breakout_volume_momentum_exit",
    atr_period: int = 14,
    atr_multiplier: float = 2.0,
    exit_lookback: int = 10,
    take_profit_pct: Optional[float] = None,
) -> Tuple[int, float, str, float]:
    """
    Verilen giriş barından itibaren sadece çıkış mantığını uygular.
    False edge analizi (rastgele giriş / sinyal karıştırma) için kullanılır.
    Döndürür: (exit_index, exit_price_raw, exit_reason, return_pct).
    """
    if entry_index < 0 or entry_index >= len(df):
        raise ValueError("entry_index geçersiz")
    entry_price_raw = float(df["Close"].iloc[entry_index])
    entry_price_effective = entry_price_raw * (1 + slippage_pct)
    mode = (strategy_mode or "").strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = "breakout_volume_momentum_exit"
    use_exit_framework = exit_mode is not None and (exit_mode.strip().lower() in VALID_EXIT_MODES)
    atr_p = atr_period
    atr_m = atr_multiplier
    exit_lb = exit_lookback

    for i in range(entry_index + 1, len(df)):
        today = df.iloc[i]
        low_price = float(today["Low"]) if "Low" in df.columns else float(today["Close"])
        close_price = float(today["Close"])
        exit_triggered = False
        exit_price_raw = 0.0
        exit_reason = ""

        if use_exit_framework:
            stop_triggered, stop_price = check_protective_stop_loss(
                low_price, entry_price_raw, stop_loss
            )
            if stop_triggered:
                exit_triggered = True
                exit_price_raw = stop_price
                exit_reason = "stop_loss"
            if not exit_triggered and exit_mode.strip().lower() == "take_profit_stop_loss" and take_profit_pct is not None:
                tp_triggered, tp_price = check_protective_take_profit(
                    close_price, entry_price_raw, take_profit_pct
                )
                if tp_triggered:
                    exit_triggered = True
                    exit_price_raw = tp_price
                    exit_reason = "take_profit"
            if not exit_triggered:
                disc_triggered, exit_reason, exit_price_raw = evaluate_discretionary_exit(
                    exit_mode, df, entry_index, i, entry_price_raw, holding_days,
                    atr_period=atr_p, atr_multiplier=atr_m, exit_lookback=exit_lb,
                )
                exit_triggered = disc_triggered
                if exit_triggered and exit_price_raw == 0.0:
                    exit_price_raw = close_price
        else:
            if low_price <= entry_price_raw * (1 - stop_loss):
                exit_triggered = True
                exit_price_raw = entry_price_raw * (1 - stop_loss)
                exit_reason = "stop_loss"
            else:
                if mode == "breakout_volume_trailing_stop":
                    highest_since = float(df["Close"].iloc[entry_index : i + 1].max())
                    if close_price < highest_since * 0.93:
                        exit_triggered = True
                        exit_price_raw = close_price
                        exit_reason = "trailing_stop"
                elif mode == "breakout_volume_atr_stop":
                    atr_val = today.get("ATR14")
                    if atr_val is not None and not (isinstance(atr_val, float) and np.isnan(atr_val)):
                        if close_price < entry_price_raw - 2.0 * float(atr_val):
                            exit_triggered = True
                            exit_price_raw = close_price
                            exit_reason = "atr_stop"
                elif mode in (
                    "breakout_volume_momentum_exit",
                    "breakout_volume_momentum_exit_semis_cycle",
                    "breakout_volume_momentum_exit_smh50",
                    "breakout_volume_momentum_exit_spy200",
                ):
                    sma20 = today.get("SMA20")
                    if sma20 is not None and not (isinstance(sma20, float) and np.isnan(sma20)) and close_price < float(sma20):
                        exit_triggered = True
                        exit_price_raw = close_price
                        exit_reason = "momentum_sma20"
                if not exit_triggered and (i - entry_index) >= holding_days:
                    exit_triggered = True
                    exit_price_raw = close_price
                    exit_reason = "time_exit"

        if exit_triggered:
            exit_price_effective = exit_price_raw * (1 - slippage_pct)
            gross = (exit_price_effective - entry_price_effective) / entry_price_effective
            return (i, exit_price_raw, exit_reason, float(gross - commission))

    exit_index = len(df) - 1
    exit_price_raw = float(df["Close"].iloc[exit_index])
    exit_price_effective = exit_price_raw * (1 - slippage_pct)
    gross = (exit_price_effective - entry_price_effective) / entry_price_effective
    return (exit_index, exit_price_raw, "end_of_data", float(gross - commission))


ENTRY_MODELS = ("next_close", "next_open", "next_open_slippage", "delayed_open")


def _entry_price_for_model(
    df: pd.DataFrame,
    bar_index: int,
    entry_model: str,
    slippage_pct: float,
) -> Tuple[float, float]:
    """Bar bar_index için entry_model'e göre (raw, effective) fiyat döndürür."""
    row = df.iloc[bar_index]
    if entry_model == "next_close":
        raw = float(row["Close"])
        effective = raw * (1 + slippage_pct)
    elif entry_model == "next_open":
        raw = float(row["Open"])
        effective = raw
    elif entry_model == "next_open_slippage":
        raw = float(row["Open"])
        effective = raw * (1 + slippage_pct)
    else:
        raw = float(row["Open"])
        effective = raw * (1 + slippage_pct)
    return raw, effective


def _breakout_strength_meets_minimum(
    row: pd.Series,
    min_breakout_strength: Optional[float],
) -> bool:
    """min_breakout_strength None ise filtre yok; aksi halde row.breakout_strength >= eşik."""
    if min_breakout_strength is None:
        return True
    raw = row.get("breakout_strength")
    if raw is None or pd.isna(raw):
        return False
    try:
        return float(raw) >= float(min_breakout_strength)
    except (TypeError, ValueError):
        return False


def _generate_trades_for_ticker(
    ticker: str,
    df: pd.DataFrame,
    holding_days: int,
    stop_loss: float,
    commission: float,
    slippage_pct: float,
    strategy_mode: str,
    volume_spike_multiplier: Optional[float] = None,
    ranking_mode: Optional[str] = None,
    exit_mode: Optional[str] = None,
    atr_period: int = 14,
    atr_multiplier: float = 2.0,
    exit_lookback: int = 10,
    take_profit_pct: Optional[float] = None,
    entry_model: Optional[str] = None,
    trailing_stop_pct: float = 0.07,
    require_volume_spike: bool = True,
    min_breakout_strength: Optional[float] = None,
) -> List[Trade]:
    """
    Tek bir ticker için mevcut strateji mantığına göre trade listesi üretir.
    Bu fonksiyon, run_simple_strategy_backtest ile aynı varsayımları ve
    sinyal/komisyon/slipaj hesaplarını kullanır.
    """
    trades: List[Trade] = []

    if df.empty:
        return trades

    required_cols = {"Close", "Volume", "SMA20", "SMA50", "PrevHigh20", "PrevAvgVolume20"}
    if not required_cols.issubset(set(df.columns)):
        logger.warning(
            "Ticker %s için backtest atlandı, eksik kolonlar: %s",
            ticker,
            required_cols - set(df.columns),
        )
        return trades

    in_position = False
    entry_price_raw = 0.0
    entry_price_effective = 0.0
    entry_index = None
    pending_signals = {
        "breakout": False,
        "volume_spike": False,
        "rsi_oversold": False,
        "trend_confirmation": False,
    }
    pending_score = 0
    # Canonical execution policy: research_entry_model backtest varsayılanı
    em = (entry_model or get_research_entry_model()).strip().lower()
    if em not in ENTRY_MODELS:
        em = get_research_entry_model()
    pending_entry = False
    pending_signal_bar: Optional[int] = None
    pending_signals_delayed: Optional[Dict[str, bool]] = None
    pending_score_delayed: int = 0
    pending_pead_score: Optional[float] = None
    pending_pead_score_delayed: Optional[float] = None

    # İndeks üzerinden gezinirken, ertesi gün alım yapabilmek için sinyal günü ile işlem gününü ayırıyoruz.
    for i in range(1, len(df) - 1):
        today = df.iloc[i]
        tomorrow = df.iloc[i + 1]

        # Delayed entry: sinyal i-2'de verildiyse bu bar (i) açılışında gir
        if em == "delayed_open" and pending_entry and pending_signal_bar is not None and i == pending_signal_bar + 2:
            in_position = True
            entry_index = i
            entry_price_raw = float(today["Open"])
            entry_price_effective = entry_price_raw * (1 + slippage_pct)
            pending_signals = pending_signals_delayed or pending_signals
            pending_score = pending_score_delayed
            pending_pead_score = pending_pead_score_delayed
            pending_entry = False
            pending_signal_bar = None

        if not in_position and not pending_entry:
            # Sinyaller: tek kaynak signals.compute_raw_signals_from_row
            raw_signals = compute_raw_signals_from_row(
                today, volume_spike_multiplier=volume_spike_multiplier
            )
            breakout = raw_signals["breakout"]
            volume_spike = raw_signals["volume_spike"]
            trend_confirmation = raw_signals["trend_confirmation"]
            rsi_oversold = raw_signals["rsi_oversold"]
            # Onay: ertesi bar kapanışı kırılma seviyesinin üstünde mi (false breakout filtre)
            breakout_confirmed = False
            if breakout and pd.notna(today.get("PrevHigh20")):
                ref = float(today["PrevHigh20"])
                tomorrow_close = float(tomorrow["Close"])
                breakout_confirmed = tomorrow_close > ref

            if _breakout_strength_meets_minimum(today, min_breakout_strength) and entry_condition_met(
                breakout,
                volume_spike,
                trend_confirmation,
                strategy_mode,
                price_above_sma50=raw_signals.get("price_above_sma50", False),
                breakout_confirmed=breakout_confirmed,
                low_vol_ok=raw_signals.get("low_vol_ok", False),
                semis_cycle_bull=raw_signals.get("semis_cycle_bull", False),
                smh_above_sma50=raw_signals.get("smh_above_sma50", False),
                spy_above_sma200=raw_signals.get("spy_above_sma200", False),
                market_spy_above_sma50=raw_signals.get("market_spy_above_sma50", True),
                vol_tradeable=raw_signals.get("vol_tradeable", True),
                alpha_quality_pass=raw_signals.get("alpha_quality_pass", True),
                pead_v1_entry=raw_signals.get("pead_v1_entry", False),
                require_volume_spike=require_volume_spike,
            ):
                if em == "delayed_open" and i + 2 >= len(df):
                    pass  # Sinyal son barlara yakınsa gecikmeli giriş yapma
                elif em == "delayed_open":
                    pending_entry = True
                    pending_signal_bar = i
                    pending_signals_delayed = {
                        "breakout": breakout,
                        "volume_spike": volume_spike,
                        "rsi_oversold": rsi_oversold,
                        "trend_confirmation": trend_confirmation,
                    }
                    pending_score_delayed = score_signals(pending_signals_delayed)
                    ps = raw_signals.get("pead_score")
                    pending_pead_score_delayed = float(ps) if ps is not None and not (isinstance(ps, float) and np.isnan(ps)) else None
                else:
                    in_position = True
                    entry_index = i + 1
                    entry_price_raw, entry_price_effective = _entry_price_for_model(
                        df, i + 1, em, slippage_pct
                    )
                    pending_signals = {
                        "breakout": breakout,
                        "volume_spike": volume_spike,
                        "rsi_oversold": rsi_oversold,
                        "trend_confirmation": trend_confirmation,
                    }
                    pending_score = score_signals(pending_signals)
                    ps2 = raw_signals.get("pead_score")
                    pending_pead_score = float(ps2) if ps2 is not None and not (isinstance(ps2, float) and np.isnan(ps2)) else None
        elif in_position:
            # Pozisyondaysak çıkış: önce koruyucu (stop_loss, take_profit), sonra strateji çıkışı.
            # Öncelik: stop_loss > take_profit > discretionary (exit_mode veya strategy_mode).
            low_price = float(today["Low"]) if "Low" in df.columns else float(today["Close"])
            close_price = float(today["Close"])

            exit_triggered = False
            exit_price_raw = 0.0
            exit_reason = ""

            if exit_mode is not None and exit_mode.strip().lower() in VALID_EXIT_MODES:
                # Yeni çıkış çerçevesi: koruyucu sonra discretionary
                stop_triggered, stop_price = check_protective_stop_loss(
                    low_price, entry_price_raw, stop_loss
                )
                if stop_triggered:
                    exit_triggered = True
                    exit_price_raw = stop_price
                    exit_reason = "stop_loss"
                if not exit_triggered and exit_mode.strip().lower() == "take_profit_stop_loss" and take_profit_pct is not None:
                    tp_triggered, tp_price = check_protective_take_profit(
                        close_price, entry_price_raw, take_profit_pct
                    )
                    if tp_triggered:
                        exit_triggered = True
                        exit_price_raw = tp_price
                        exit_reason = "take_profit"
                if not exit_triggered:
                    disc_triggered, exit_reason, exit_price_raw = evaluate_discretionary_exit(
                        exit_mode,
                        df,
                        entry_index,
                        i,
                        entry_price_raw,
                        holding_days,
                        atr_period=atr_period,
                        atr_multiplier=atr_multiplier,
                        exit_lookback=exit_lookback,
                    )
                    exit_triggered = disc_triggered
                    if exit_triggered and exit_price_raw == 0.0:
                        exit_price_raw = close_price
            else:
                # Eski davranış: strategy_mode ile çıkış (geriye dönük uyumluluk)
                if low_price <= entry_price_raw * (1 - stop_loss):
                    exit_triggered = True
                    exit_price_raw = entry_price_raw * (1 - stop_loss)
                    exit_reason = "stop_loss"
                else:
                    if strategy_mode == "breakout_volume_trailing_stop":
                        highest_since = float(df["Close"].iloc[entry_index : i + 1].max())
                        trailing_stop = highest_since * (1.0 - trailing_stop_pct)
                        if close_price < trailing_stop:
                            exit_triggered = True
                            exit_price_raw = close_price
                            exit_reason = "trailing_stop"
                    elif strategy_mode == "breakout_volume_atr_stop":
                        atr_val = today.get("ATR14")
                        if atr_val is not None and not (isinstance(atr_val, float) and np.isnan(atr_val)):
                            stop_level = entry_price_raw - 2.0 * float(atr_val)
                            if close_price < stop_level:
                                exit_triggered = True
                                exit_price_raw = close_price
                                exit_reason = "atr_stop"
                    elif strategy_mode in (
                        "breakout_volume_momentum_exit",
                        "breakout_volume_momentum_exit_semis_cycle",
                        "breakout_volume_momentum_exit_smh50",
                        "breakout_volume_momentum_exit_spy200",
                    ):
                        sma20 = today.get("SMA20")
                        if sma20 is not None and not (isinstance(sma20, float) and np.isnan(sma20)):
                            if close_price < float(sma20):
                                exit_triggered = True
                                exit_price_raw = close_price
                                exit_reason = "momentum_exit"
                    if not exit_triggered and (i - entry_index) >= holding_days:
                        exit_triggered = True
                        exit_price_raw = close_price
                        exit_reason = "time_exit"

            if not exit_triggered:
                continue
            exit_index = i

            entry_date = df.index[entry_index]
            exit_date = df.index[exit_index]

            period_prices = df["Close"].iloc[entry_index: exit_index + 1]

            exit_price_effective = exit_price_raw * (1 - slippage_pct)
            gross_return = (exit_price_effective - entry_price_effective) / entry_price_effective
            trade_return = gross_return - commission
            trade_drawdown = _compute_trade_drawdown(period_prices)

            entry_row = df.iloc[entry_index]
            ranking_score = compute_ranking_score(
                ranking_mode or "baseline",
                entry_row.get("breakout_strength"),
                entry_row.get("volume_ratio"),
                entry_row.get("trend_strength"),
                int(pending_score),
            )
            trades.append(
                Trade(
                    ticker=ticker,
                    entry_date=entry_date,
                    exit_date=exit_date,
                    entry_price_raw=entry_price_raw,
                    entry_price_effective=entry_price_effective,
                    exit_price_raw=exit_price_raw,
                    exit_price_effective=exit_price_effective,
                    exit_reason=exit_reason,
                    return_pct=float(trade_return),
                    max_drawdown_pct=float(trade_drawdown),
                    breakout=bool(pending_signals.get("breakout")),
                    volume_spike=bool(pending_signals.get("volume_spike")),
                    trend_confirmation=bool(pending_signals.get("trend_confirmation")),
                    score_at_entry=int(pending_score),
                    strategy_mode=strategy_mode,
                    ranking_score=ranking_score,
                    pead_score_at_entry=pending_pead_score,
                )
            )

            in_position = False
            entry_price_raw = 0.0
            entry_price_effective = 0.0
            entry_index = None
            pending_signals = {
                "breakout": False,
                "volume_spike": False,
                "rsi_oversold": False,
                "trend_confirmation": False,
            }
            pending_score = 0

    # Veri seti sonuna gelindiğinde hala açık pozisyon varsa,
    # son gün kapanışından çıkış varsayılır.
    if in_position and entry_index is not None:
        exit_index = len(df) - 1
        exit_price_raw = float(df["Close"].iloc[exit_index])
        exit_reason = "end_of_data"

        entry_date = df.index[entry_index]
        exit_date = df.index[exit_index]

        period_prices = df["Close"].iloc[entry_index: exit_index + 1]

        exit_price_effective = exit_price_raw * (1 - slippage_pct)
        gross_return = (exit_price_effective - entry_price_effective) / entry_price_effective
        trade_return = gross_return - commission
        trade_drawdown = _compute_trade_drawdown(period_prices)

        entry_row = df.iloc[entry_index]
        ranking_score = compute_ranking_score(
            ranking_mode or "baseline",
            entry_row.get("breakout_strength"),
            entry_row.get("volume_ratio"),
            entry_row.get("trend_strength"),
            int(pending_score),
        )
        trades.append(
            Trade(
                ticker=ticker,
                entry_date=entry_date,
                exit_date=exit_date,
                entry_price_raw=entry_price_raw,
                entry_price_effective=entry_price_effective,
                exit_price_raw=exit_price_raw,
                exit_price_effective=exit_price_effective,
                exit_reason=exit_reason,
                return_pct=float(trade_return),
                max_drawdown_pct=float(trade_drawdown),
                breakout=bool(pending_signals.get("breakout")),
                volume_spike=bool(pending_signals.get("volume_spike")),
                trend_confirmation=bool(pending_signals.get("trend_confirmation")),
                score_at_entry=int(pending_score),
                strategy_mode=strategy_mode,
                ranking_score=ranking_score,
                pead_score_at_entry=pending_pead_score,
            )
        )

    return trades


def apply_pead_v1_score_ranking(trades: List[Trade], strategy_mode: str) -> List[Trade]:
    """
    alpha_pead_v1: pead_score sabit eşik yerine günlük aday havuzunda sıralama.

    - top_n: aynı giriş gününde pead_score (azalan) ile ilk N işlem.
    - percentile: o gün aday skorlarının yüzdelik dilim eşiği üstü.
    - none: filtre yok (tam kapsam).
    """
    mode = (strategy_mode or "").strip().lower()
    if mode != "alpha_pead_v1" or not trades:
        return trades

    from .signals import (
        PEAD_V1_SCORE_CANDIDATE_PERCENTILE,
        PEAD_V1_SCORE_RANK_MODE,
        PEAD_V1_SCORE_TOP_N_PER_DAY,
    )

    rm = (PEAD_V1_SCORE_RANK_MODE or "top_n").strip().lower()
    if rm == "none":
        return trades

    def _sort_key(t: Trade) -> Tuple[float, str]:
        ps = t.pead_score_at_entry
        if ps is None or (isinstance(ps, float) and np.isnan(ps)):
            return (float("-inf"), t.ticker)
        return (-float(ps), t.ticker)

    by_day: Dict[pd.Timestamp, List[Trade]] = defaultdict(list)
    for t in trades:
        by_day[pd.Timestamp(t.entry_date).normalize()].append(t)

    kept: List[Trade] = []
    for day in sorted(by_day.keys()):
        day_trades = by_day[day]
        if rm == "top_n":
            scored = sorted(day_trades, key=_sort_key)
            n = int(PEAD_V1_SCORE_TOP_N_PER_DAY)
            if n <= 0:
                continue
            kept.extend(scored[:n])
        elif rm == "percentile":
            scores: List[float] = []
            for t in day_trades:
                ps = t.pead_score_at_entry
                if ps is not None and not (isinstance(ps, float) and np.isnan(ps)):
                    scores.append(float(ps))
            if not scores:
                continue
            q = float(
                np.percentile(
                    np.asarray(scores, dtype=float),
                    float(PEAD_V1_SCORE_CANDIDATE_PERCENTILE),
                )
            )
            for t in day_trades:
                ps = t.pead_score_at_entry
                if ps is None or (isinstance(ps, float) and np.isnan(ps)):
                    continue
                if float(ps) >= q - 1e-12:
                    kept.append(t)
        else:
            kept.extend(day_trades)

    return kept


def run_simple_strategy_backtest(
    data_by_ticker: Dict[str, pd.DataFrame],
    holding_days: Optional[int] = None,
    stop_loss: Optional[float] = None,
    strategy_mode: Optional[str] = None,
    trade_log_path: str | Path | None = None,
    volume_spike_multiplier: Optional[float] = None,
    exit_mode: Optional[str] = None,
    atr_period: Optional[int] = None,
    atr_multiplier: Optional[float] = None,
    exit_lookback: Optional[int] = None,
    take_profit_pct: Optional[float] = None,
    entry_model: Optional[str] = None,
    return_trades: bool = False,
    require_volume_spike: bool = True,
    min_breakout_strength: Optional[float] = None,
) -> Union[BacktestSummary, Tuple[BacktestSummary, List[Trade]]]:
    """
    Basit strateji:
    - Giriş: signals.entry_condition_met (strateji moduna göre; breakout_volume_* için volume_spike zorunlu).
    - Çıkış: exit_mode verilmişse modüler exit_rules; verilmezse strategy_mode’a göre eski davranış.

    Varsayımlar:
    - Aynı anda yalnızca tek pozisyon var kabul edilir (basitlik için).
    - Komisyon, kayma, temettü, vergi ve likidite göz ardı edilir.
    """
    holding_days = holding_days or BACKTEST_SETTINGS.holding_days
    stop_loss = stop_loss or BACKTEST_SETTINGS.stop_loss
    commission = BACKTEST_SETTINGS.commission_per_trade
    slippage_pct = BACKTEST_SETTINGS.slippage_pct
    mode = (strategy_mode or BACKTEST_SETTINGS.strategy_mode).strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = BACKTEST_SETTINGS.strategy_mode
    atr_period = atr_period if atr_period is not None else EXIT_SETTINGS.atr_period
    atr_multiplier = atr_multiplier if atr_multiplier is not None else EXIT_SETTINGS.atr_multiplier
    exit_lookback = exit_lookback if exit_lookback is not None else EXIT_SETTINGS.exit_lookback
    take_profit_pct = take_profit_pct if take_profit_pct is not None else EXIT_SETTINGS.take_profit_pct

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
            entry_model=entry_model,
            require_volume_spike=require_volume_spike,
            min_breakout_strength=min_breakout_strength,
        )
        trades.extend(ticker_trades)

    trades = apply_pead_v1_score_ranking(trades, mode)

    if not trades:
        logger.info("Backtest için geçerli trade bulunamadı.")
        return BacktestSummary(
            total_trades=0,
            win_rate=0.0,
            average_return=0.0,
            max_drawdown=0.0,
            cumulative_return=0.0,
        )

    # Trade sırasına göre özsermaye eğrisini yeniden kuruyoruz.
    current_equity = 1.0  # Birim sermaye ile başlıyoruz.
    equity_curve: List[float] = [current_equity]
    returns_list: List[float] = []

    for t in trades:
        current_equity *= 1 + t.return_pct
        equity_curve.append(current_equity)
        returns_list.append(t.return_pct)

    returns = np.array(returns_list, dtype=float)
    wins = returns[returns > 0]
    win_rate = float(len(wins) / len(returns))
    average_return = float(returns.mean())

    equity_series = pd.Series(equity_curve)
    running_max = equity_series.cummax()
    dd_series = (equity_series - running_max) / running_max
    max_drawdown = float(dd_series.min()) if not dd_series.empty else 0.0

    cumulative_return = float(equity_series.iloc[-1] - 1.0)

    summary = BacktestSummary(
        total_trades=len(trades),
        win_rate=win_rate,
        average_return=average_return,
        max_drawdown=max_drawdown,
        cumulative_return=cumulative_return,
    )

    logger.info("Backtest özeti: %s", summary)

    if trade_log_path is not None:
        _export_trade_log(trades, trade_log_path)

    if return_trades:
        return (summary, trades)
    return summary


def get_all_candidate_trades(
    data_by_ticker: Dict[str, pd.DataFrame],
    holding_days: Optional[int] = None,
    stop_loss: Optional[float] = None,
    strategy_mode: Optional[str] = None,
    volume_spike_multiplier: Optional[float] = None,
    ranking_mode: Optional[str] = None,
    exit_mode: Optional[str] = None,
    atr_period: Optional[int] = None,
    atr_multiplier: Optional[float] = None,
    exit_lookback: Optional[int] = None,
    take_profit_pct: Optional[float] = None,
    trailing_stop_pct: float = 0.07,
    require_volume_spike: bool = True,
    min_breakout_strength: Optional[float] = None,
) -> List[Trade]:
    """
    Tüm ticker'lar için aday trade listesini üretir (portföy slot filtrelemesi yok).
    Portfolio construction katmanında sıralama ve slot seçimi için kullanılır.
    """
    holding_days = holding_days or BACKTEST_SETTINGS.holding_days
    stop_loss = stop_loss or BACKTEST_SETTINGS.stop_loss
    commission = BACKTEST_SETTINGS.commission_per_trade
    slippage_pct = BACKTEST_SETTINGS.slippage_pct
    mode = (strategy_mode or BACKTEST_SETTINGS.strategy_mode).strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = BACKTEST_SETTINGS.strategy_mode
    rank_mode = (ranking_mode or "baseline").strip().lower()
    atr_p = atr_period if atr_period is not None else EXIT_SETTINGS.atr_period
    atr_m = atr_multiplier if atr_multiplier is not None else EXIT_SETTINGS.atr_multiplier
    exit_lb = exit_lookback if exit_lookback is not None else EXIT_SETTINGS.exit_lookback
    tp_pct = take_profit_pct if take_profit_pct is not None else EXIT_SETTINGS.take_profit_pct

    all_trades: List[Trade] = []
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
            ranking_mode=rank_mode,
            exit_mode=exit_mode,
            atr_period=atr_p,
            atr_multiplier=atr_m,
            exit_lookback=exit_lb,
            take_profit_pct=tp_pct,
            trailing_stop_pct=trailing_stop_pct,
            require_volume_spike=require_volume_spike,
            min_breakout_strength=min_breakout_strength,
        )
        all_trades.extend(ticker_trades)
    if mode == "alpha_pead_v1":
        pead_bar_count = count_pead_v1_signals_in_data(
            data_by_ticker,
            volume_spike_multiplier=volume_spike_multiplier,
        )
        n_before = len(all_trades)
        all_trades = apply_pead_v1_score_ranking(all_trades, mode)
        logger.info(
            "alpha_pead_v1 debug: PEAD_SIGNAL_COUNT (bar)=%s, aday_trade=%s (pead_score sıralaması öncesi=%s)",
            pead_bar_count,
            len(all_trades),
            n_before,
        )
        bar_scores: List[float] = []
        for _, df in data_by_ticker.items():
            if df is None or df.empty:
                continue
            for i in range(len(df)):
                sc = compute_pead_v1_score_from_row(df.iloc[i])
                if sc is not None and not (isinstance(sc, float) and np.isnan(sc)):
                    bar_scores.append(float(sc))
        if bar_scores:
            arr = np.asarray(bar_scores, dtype=float)
            logger.info(
                "alpha_pead_v1 skor dağılımı (tüm bar): mean=%.4f min=%.4f max=%.4f n=%s",
                float(arr.mean()),
                float(arr.min()),
                float(arr.max()),
                len(bar_scores),
            )
        trade_ps = [
            float(t.pead_score_at_entry)
            for t in all_trades
            if t.pead_score_at_entry is not None
            and not (isinstance(t.pead_score_at_entry, float) and np.isnan(t.pead_score_at_entry))
        ]
        if trade_ps:
            tarr = np.asarray(trade_ps, dtype=float)
            logger.info(
                "alpha_pead_v1 skor özet (işlem): mean=%.4f min=%.4f max=%.4f n=%s",
                float(tarr.mean()),
                float(tarr.min()),
                float(tarr.max()),
                len(trade_ps),
            )
            logger.info(
                "alpha_pead_v1 skor (işlem başına): %s",
                [round(x, 4) for x in trade_ps],
            )
        else:
            logger.info("alpha_pead_v1 skor (işlem): (yok — aday işlem yok veya skor kaydı yok)")
    return all_trades


def run_portfolio_backtest(
    data_by_ticker: Dict[str, pd.DataFrame],
    holding_days: Optional[int] = None,
    stop_loss: Optional[float] = None,
    max_positions: int = 3,
    strategy_mode: Optional[str] = None,
    trade_log_path: str | Path | None = None,
    volume_spike_multiplier: Optional[float] = None,
    equity_curve_path: str | Path | None = None,
    ranking_mode: Optional[str] = None,
    exit_mode: Optional[str] = None,
    atr_period: Optional[int] = None,
    atr_multiplier: Optional[float] = None,
    exit_lookback: Optional[int] = None,
    take_profit_pct: Optional[float] = None,
    trailing_stop_pct: float = 0.07,
    rng: Optional[np.random.Generator] = None,
    require_volume_spike: bool = True,
    min_breakout_strength: Optional[float] = None,
) -> BacktestSummary:
    """
    Basit portföy backtest'i:
    - Aynı strateji sinyallerini ve trade tanımını kullanır.
    - Aynı anda en fazla max_positions adet pozisyon tutulur.
    - Aynı tarihte birden fazla trade giriş fırsatı varsa, ranking_mode'a göre ranking_score
      (veya baseline'da score_at_entry) yüksek olandan başlanarak boş slotlara yerleştirilir;
      eşit skorda ticker alfabetik kırılım uygulanır (deterministik).
    - Eşit ağırlık yaklaşımı kullanılır: her trade portföyün yaklaşık 1/max_positions kadarını temsil eder.
      (Bu, tam nakit akışını modellemez; README'de açıkça belirtilen bir yaklaşım varsayımıdır.)
    - equity_curve_path verilirse (date, equity) satırları CSV olarak yazılır.
    """
    holding_days = holding_days or BACKTEST_SETTINGS.holding_days
    stop_loss = stop_loss or BACKTEST_SETTINGS.stop_loss
    commission = BACKTEST_SETTINGS.commission_per_trade
    slippage_pct = BACKTEST_SETTINGS.slippage_pct
    mode = (strategy_mode or BACKTEST_SETTINGS.strategy_mode).strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = BACKTEST_SETTINGS.strategy_mode

    rank_mode = (ranking_mode or "baseline").strip().lower()
    atr_p = atr_period if atr_period is not None else EXIT_SETTINGS.atr_period
    atr_m = atr_multiplier if atr_multiplier is not None else EXIT_SETTINGS.atr_multiplier
    exit_lb = exit_lookback if exit_lookback is not None else EXIT_SETTINGS.exit_lookback
    tp_pct = take_profit_pct if take_profit_pct is not None else EXIT_SETTINGS.take_profit_pct

    all_trades: List[Trade] = []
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
            ranking_mode=rank_mode,
            exit_mode=exit_mode,
            atr_period=atr_p,
            atr_multiplier=atr_m,
            exit_lookback=exit_lb,
            take_profit_pct=tp_pct,
            trailing_stop_pct=trailing_stop_pct,
            require_volume_spike=require_volume_spike,
            min_breakout_strength=min_breakout_strength,
        )
        all_trades.extend(ticker_trades)

    all_trades = apply_pead_v1_score_ranking(all_trades, mode)

    if not all_trades:
        logger.info("Portföy backtest için geçerli trade bulunamadı.")
        if trade_log_path is not None:
            _export_portfolio_trade_log([], trade_log_path)
            _export_portfolio_validation(
                accepted_trades=[],
                portfolio_slots=[],
                all_trades=[],
                max_positions=max_positions,
                output_path=Path(str(trade_log_path)).with_name("portfolio_validation.csv"),
            )
        return BacktestSummary(
            total_trades=0,
            win_rate=0.0,
            average_return=0.0,
            max_drawdown=0.0,
            cumulative_return=0.0,
        )

    # Giriş tarihi + sıralama skoruna göre sıralama.
    # ranking_mode == "random" ise aynı gün gelen sinyaller arasında rastgele seçim yapılır.
    if rank_mode == "random":
        if rng is None:
            rng = np.random.default_rng()
        rand_keys = {id(t): float(rng.random()) for t in all_trades}
        sorted_trades = sorted(
            all_trades,
            key=lambda t: (t.entry_date, rand_keys[id(t)], t.ticker),
        )
    else:
        # Deterministik: ranking_score (azalan), ardından ticker.
        sorted_trades = sorted(
            all_trades,
            key=lambda t: (t.entry_date, -t.ranking_score, t.ticker),
        )

    accepted_trades: List[Trade] = []
    portfolio_slots: List[int] = []
    open_positions: List[Dict[str, object]] = []  # {"exit_date": ..., "slot": int}

    for trade in sorted_trades:
        # Önce bu trade'in giriş tarihinden önce kapanmış pozisyonları temizle.
        open_positions = [
            pos for pos in open_positions if pos["exit_date"] >= trade.entry_date
        ]

        if len(open_positions) >= max_positions:
            continue

        # Boşta olan en küçük slot numarasını bul.
        used_slots = {int(pos["slot"]) for pos in open_positions}
        for candidate_slot in range(1, max_positions + 1):
            if candidate_slot not in used_slots:
                slot = candidate_slot
                break

        accepted_trades.append(trade)
        portfolio_slots.append(slot)
        open_positions.append({"exit_date": trade.exit_date, "slot": slot})

    if not accepted_trades:
        logger.info("Portföy kısıtları nedeniyle hiçbir trade seçilemedi.")
        if trade_log_path is not None:
            _export_portfolio_trade_log([], trade_log_path)
            _export_portfolio_validation(
                accepted_trades=[],
                portfolio_slots=[],
                all_trades=all_trades,
                max_positions=max_positions,
                output_path=Path(str(trade_log_path)).with_name("portfolio_validation.csv"),
            )
        return BacktestSummary(
            total_trades=0,
            win_rate=0.0,
            average_return=0.0,
            max_drawdown=0.0,
            cumulative_return=0.0,
        )

    # Günlük mark-to-market (zaman ekseninde) equity hesabı:
    # Portföy aynı anda birden fazla pozisyon tutabileceği için,
    # equity güncellemelerini "trade sırasına" değil "exit tarihi sırasına" göre yapıyoruz.
    accepted_trades_with_slots = list(zip(accepted_trades, portfolio_slots))
    accepted_trades_with_slots.sort(key=lambda x: (x[0].exit_date, x[0].ticker))
    accepted_trades = [t for t, _ in accepted_trades_with_slots]
    portfolio_slots = [slot for _, slot in accepted_trades_with_slots]

    all_entry_dates = [t.entry_date for t in accepted_trades]
    all_exit_dates = [t.exit_date for t in accepted_trades]

    returns_list: List[float] = [t.return_pct for t in accepted_trades]

    if not all_entry_dates:
        equity_curve = [1.0]
    else:
        min_day = min(all_entry_dates).normalize()
        max_day = max(all_exit_dates).normalize()

        date_range = pd.date_range(start=min_day, end=max_day, freq="D")

        from collections import defaultdict as _defaultdict

        exit_returns: dict[pd.Timestamp, List[float]] = _defaultdict(list)
        for t in accepted_trades:
            exit_returns[t.exit_date.normalize()].append(float(t.return_pct))

        current_equity = 1.0
        equity_by_day: dict[pd.Timestamp, float] = {}
        for day in date_range:
            day_returns = exit_returns.get(day, [])
            for r in day_returns:
                portfolio_return = r / max_positions
                current_equity *= 1 + portfolio_return
            equity_by_day[day] = current_equity

        # Mevcut export mantığı (len(equity_curve) == len(accepted_trades) + 1)
        # bozulmasın diye, equity_curve değerlerini kabul edilen trade'lerin exit günündeki
        # mark-to-market equity'sinden türetiyoruz.
        equity_curve = [1.0] + [
            float(equity_by_day.get(t.exit_date.normalize(), current_equity))
            for t in accepted_trades
        ]

    returns = np.array(returns_list, dtype=float)
    wins = returns[returns > 0]
    win_rate = float(len(wins) / len(returns)) if len(returns) > 0 else 0.0
    average_return = float(returns.mean()) if len(returns) > 0 else 0.0

    equity_series = pd.Series(equity_curve)
    running_max = equity_series.cummax()
    dd_series = (equity_series - running_max) / running_max
    max_drawdown = float(dd_series.min()) if not dd_series.empty else 0.0

    cumulative_return = float(equity_series.iloc[-1] - 1.0)

    summary = BacktestSummary(
        total_trades=len(accepted_trades),
        win_rate=win_rate,
        average_return=average_return,
        max_drawdown=max_drawdown,
        cumulative_return=cumulative_return,
    )

    logger.info("Portföy backtest özeti: %s", summary)

    if trade_log_path is not None:
        _export_portfolio_trade_log(
            list(zip(accepted_trades, portfolio_slots)), trade_log_path
        )
        _export_portfolio_validation(
            accepted_trades=accepted_trades,
            portfolio_slots=portfolio_slots,
            all_trades=all_trades,
            max_positions=max_positions,
            output_path=Path(str(trade_log_path)).with_name("portfolio_validation.csv"),
        )

    if equity_curve_path is not None:
        _export_portfolio_equity_curve(
            accepted_trades=accepted_trades,
            equity_curve=equity_curve,
            output_path=Path(str(equity_curve_path)),
        )

    return summary


def _export_portfolio_equity_curve(
    accepted_trades: List[Trade],
    equity_curve: List[float],
    output_path: Path,
) -> Path:
    """
    Portföy equity curve'ünü (tarih, equity) CSV olarak yazar.
    İlk satır: ilk trade giriş tarihi, 1.0; sonraki satırlar: her trade çıkış tarihi ve güncel equity.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    if not accepted_trades or len(equity_curve) != len(accepted_trades) + 1:
        pd.DataFrame(rows).to_csv(output_path, index=False)
        return output_path
    rows.append({"date": accepted_trades[0].entry_date.strftime("%Y-%m-%d"), "equity": 1.0})
    for i, trade in enumerate(accepted_trades):
        rows.append({
            "date": trade.exit_date.strftime("%Y-%m-%d"),
            "equity": equity_curve[i + 1],
        })
    pd.DataFrame(rows).to_csv(output_path, index=False)
    logger.info("Portföy equity curve CSV olarak kaydedildi: %s", output_path)
    return output_path


def _export_trade_log(trades: List[Trade], output_path: str | Path) -> Path:
    """
    Tamamlanmış trade'leri CSV olarak dışa aktarır.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for t in trades:
        records.append(
            {
                "ticker": t.ticker,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "entry_price_raw": t.entry_price_raw,
                "entry_price_effective": t.entry_price_effective,
                "exit_price_raw": t.exit_price_raw,
                "exit_price_effective": t.exit_price_effective,
                "exit_reason": t.exit_reason,
                "return_pct": t.return_pct,
                "max_drawdown_trade": t.max_drawdown_pct,
                "breakout": t.breakout,
                "volume_spike": t.volume_spike,
                "trend_confirmation": t.trend_confirmation,
                "score_at_entry": t.score_at_entry,
                "strategy_mode": t.strategy_mode,
            }
        )

    df = pd.DataFrame.from_records(records)
    df.to_csv(output_path, index=False)
    logger.info("Trade log CSV olarak kaydedildi: %s", output_path)
    return output_path


def _export_portfolio_trade_log(
    trades_with_slots: List[tuple[Trade, int]], output_path: str | Path
) -> Path:
    """
    Portföy backtest'inde seçilen trade'leri CSV olarak dışa aktarır.
    Kategori bilgisi üst katmanda (main) ticker -> kategori eşlemesiyle eklenir.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for trade, slot in trades_with_slots:
        records.append(
            {
                "ticker": trade.ticker,
                "entry_date": trade.entry_date,
                "exit_date": trade.exit_date,
                "entry_price_effective": trade.entry_price_effective,
                "exit_price_effective": trade.exit_price_effective,
                "exit_reason": trade.exit_reason,
                "return_pct": trade.return_pct,
                "score_at_entry": trade.score_at_entry,
                "portfolio_slot": slot,
                "strategy_mode": trade.strategy_mode,
            }
        )

    df = pd.DataFrame.from_records(records)
    df.to_csv(output_path, index=False)
    logger.info("Portföy trade log CSV olarak kaydedildi: %s", output_path)
    return output_path


def _export_portfolio_validation(
    accepted_trades: List[Trade],
    portfolio_slots: List[int],
    all_trades: List[Trade],
    max_positions: int,
    output_path: Path,
) -> Path:
    """
    Portföy backtest'inin temel tutarlılık kontrolleri için basit bir doğrulama raporu üretir.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_accepted = len(accepted_trades)
    unique_tickers = len({t.ticker for t in accepted_trades}) if accepted_trades else 0
    max_slot_used = max(portfolio_slots) if portfolio_slots else 0

    # Slot çakışma (overlap) kontrolü: aynı slotta zaman aralığı çakışan trade sayısı.
    overlap_violations = 0
    trades_by_slot: Dict[int, List[Trade]] = {}
    for trade, slot in zip(accepted_trades, portfolio_slots):
        trades_by_slot.setdefault(slot, []).append(trade)

    for slot, trades in trades_by_slot.items():
        sorted_trades = sorted(trades, key=lambda t: t.entry_date)
        last_exit = None
        for t in sorted_trades:
            if last_exit is not None and t.entry_date <= last_exit:
                overlap_violations += 1
            last_exit = max(last_exit, t.exit_date) if last_exit is not None else t.exit_date

    avg_trades_per_slot = (
        total_accepted / max_slot_used if max_slot_used > 0 else 0.0
    )

    # Ortalama elde tutma süresi (gün).
    if accepted_trades:
        durations = [
            (t.exit_date - t.entry_date).days for t in accepted_trades
        ]
        avg_holding_duration = float(sum(durations) / len(durations))
    else:
        avg_holding_duration = 0.0

    # Aynı gün birden fazla giriş denemesi olan gün sayısı.
    same_day_competing = 0
    if all_trades:
        counts_by_date: Dict[pd.Timestamp, int] = {}
        for t in all_trades:
            counts_by_date[t.entry_date] = counts_by_date.get(t.entry_date, 0) + 1
        same_day_competing = sum(1 for c in counts_by_date.values() if c > 1)

    skipped_due_to_capacity = max(len(all_trades) - total_accepted, 0)

    record = {
        "total_accepted_trades": total_accepted,
        "unique_tickers_traded": unique_tickers,
        "max_portfolio_slot_used": max_slot_used,
        "slot_overlap_violations": overlap_violations,
        "average_trades_per_slot": avg_trades_per_slot,
        "average_holding_duration_days": avg_holding_duration,
        "same_day_competing_signals_days": same_day_competing,
        "skipped_trades_due_to_full_capacity": skipped_due_to_capacity,
        "max_positions_config": max_positions,
    }

    df = pd.DataFrame([record])
    df.to_csv(output_path, index=False)
    logger.info("Portföy doğrulama raporu CSV olarak kaydedildi: %s", output_path)

    # Terminalde kısa bir özet.
    logger.info("Portföy doğrulama özeti:")
    print(df.to_string(index=False))

    return output_path

