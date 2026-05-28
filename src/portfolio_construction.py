# -*- coding: utf-8 -*-
"""
Portfolio Construction Layer.

Sinyal -> portföy -> trade akışı için pozisyon limiti, sermaye dağılımı ve
portföy seviyesinde getiri/drawdown hesaplaması. Araştırma/simülasyon aracıdır.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .backtest import Trade, get_all_candidate_trades
from config.settings import BACKTEST_SETTINGS, EXIT_SETTINGS

logger = logging.getLogger(__name__)

# Pozisyon büyüklük modları
POSITION_SIZING_EQUAL_WEIGHT = "equal_weight"
POSITION_SIZING_EQUAL_WEIGHT_ACTIVE = "equal_weight_active"
POSITION_SIZING_FIXED_FRACTION = "fixed_fraction"


@dataclass
class EnrichedTrade:
    """Portföy katmanıyla zenginleştirilmiş trade kaydı."""
    trade: Trade
    slot: int
    position_weight: float
    allocated_capital_at_entry: float
    portfolio_equity_at_entry: float
    portfolio_equity_at_exit: float
    holding_days: int


@dataclass
class PortfolioResult:
    """Portföy simülasyonu çıktısı."""
    enriched_trades: List[EnrichedTrade] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    equity_dates: List[pd.Timestamp] = field(default_factory=list)
    total_trades: int = 0
    total_candidate_trades: int = 0
    skipped_trades_due_to_full_capacity: int = 0
    same_day_competing_signal_days: int = 0
    average_signals_per_active_day: float = 0.0
    win_rate: float = 0.0
    cumulative_return: float = 0.0
    max_drawdown: float = 0.0
    average_return_per_trade: float = 0.0
    average_holding_duration_days: float = 0.0
    average_concurrent_positions: float = 0.0
    utilization_ratio: float = 0.0


def select_portfolio_signals(
    signals_df: pd.DataFrame,
    max_positions: int,
    sector_map: Optional[Dict[str, str]] = None,
    max_per_sector: int = 2,
    ranking_column: str = "ranking_score",
) -> pd.DataFrame:
    """
    Sinyal DataFrame'inden portföye girecek sinyalleri seçer (90 gün roadmap).

    Mantık:
    1. ranking_column'a göre azalan sırala.
    2. sector_map verilmişse sektör başına en fazla max_per_sector sinyal.
    3. (İleride) Korelasyon filtresi placeholder.
    4. En fazla max_positions sinyal seç.

    Döndürür: Seçilen sinyallerin DataFrame'i (orijinal kolonlar korunur).
    """
    if signals_df is None or signals_df.empty or max_positions <= 0:
        return pd.DataFrame()
    if ranking_column not in signals_df.columns:
        return signals_df.head(max_positions)
    df = signals_df.sort_values(ranking_column, ascending=False).reset_index(drop=True)
    if sector_map is None or not sector_map:
        return df.head(max_positions)

    # Sektör sınırı: her sektörden en fazla max_per_sector
    df = df.copy()
    df["_sector"] = df["ticker"].map(lambda t: sector_map.get(str(t), "UNKNOWN"))
    selected: List[int] = []
    sector_count: Dict[str, int] = {}
    for idx, row in df.iterrows():
        if len(selected) >= max_positions:
            break
        sec = row["_sector"]
        if sector_count.get(sec, 0) >= max_per_sector:
            continue
        selected.append(idx)
        sector_count[sec] = sector_count.get(sec, 0) + 1
    out = df.loc[selected].drop(columns=["_sector"], errors="ignore")
    return out.reset_index(drop=True)


def rank_candidates(
    all_trades: List[Trade],
    ranking_mode: str = "baseline",
) -> List[Trade]:
    """
    Aday trade'leri giriş tarihi, skor (azalan) ve ticker'a göre sıralar.
    Mevcut yapı: Trade.ranking_score ve Trade.score_at_entry kullanılır.
    """
    if not all_trades:
        return []
    # Deterministik: entry_date, -ranking_score, ticker
    return sorted(
        all_trades,
        key=lambda t: (t.entry_date, -t.ranking_score, t.ticker),
    )


def select_positions_for_day(
    sorted_trades: List[Trade],
    max_positions: int,
) -> Tuple[List[Trade], List[int], List[int]]:
    """
    Slot doldurma: aynı anda en fazla max_positions pozisyon.
    Döndürür: (kabul_edilen_trade_listesi, slot_numaraları, her_trade_için_giriş_anındaki_açık_pozisyon_sayısı).
    """
    accepted: List[Trade] = []
    slots: List[int] = []
    n_open_at_entry: List[int] = []

    open_positions: List[Tuple[pd.Timestamp, int]] = []  # (exit_date, slot)

    for trade in sorted_trades:
        # Bu trade'in giriş tarihinden önce kapanmış pozisyonları çıkar
        open_positions = [
            (ex, sl) for ex, sl in open_positions if ex >= trade.entry_date
        ]
        if len(open_positions) >= max_positions:
            continue
        used = {sl for _, sl in open_positions}
        slot = 1
        for s in range(1, max_positions + 1):
            if s not in used:
                slot = s
                break
        n_open = len(open_positions) + 1
        accepted.append(trade)
        slots.append(slot)
        n_open_at_entry.append(n_open)
        open_positions.append((trade.exit_date, slot))

    return accepted, slots, n_open_at_entry


def allocate_position_weights(
    accepted_trades: List[Trade],
    slots: List[int],
    n_open_at_entry: List[int],
    position_sizing: str,
    max_positions: int,
    fixed_position_size: Optional[float] = None,
) -> List[float]:
    """
    Her kabul edilen trade için pozisyon ağırlığı (0-1) döner.
    Toplam ağırlıklar giriş anında %100'ü geçmez.
    """
    weights: List[float] = []
    mode = (position_sizing or POSITION_SIZING_EQUAL_WEIGHT).strip().lower()

    for i in range(len(accepted_trades)):
        if mode == POSITION_SIZING_FIXED_FRACTION and fixed_position_size is not None:
            w = min(1.0, max(0.0, float(fixed_position_size)))
        elif mode == POSITION_SIZING_EQUAL_WEIGHT_ACTIVE:
            n = n_open_at_entry[i] if i < len(n_open_at_entry) else max_positions
            w = 1.0 / n if n > 0 else 1.0 / max_positions
        else:
            w = 1.0 / max_positions
        weights.append(w)
    return weights


def simulate_portfolio(
    accepted_trades: List[Trade],
    weights: List[float],
    slots: Optional[List[int]] = None,
    initial_equity: float = 1.0,
) -> Tuple[List[EnrichedTrade], List[float], List[pd.Timestamp]]:
    """
    Kronolojik sırada trade'leri işleyerek portföy özsermayesini günceller.
    Getiri: equity_curve üzerinden (final/initial - 1); sum(trade_returns) değil.
    """
    if not accepted_trades or len(weights) != len(accepted_trades):
        return [], [initial_equity], []
    if slots is None:
        slots = [0] * len(accepted_trades)

    equity = initial_equity
    equity_curve: List[float] = [equity]
    equity_dates: List[pd.Timestamp] = []
    enriched: List[EnrichedTrade] = []

    for i, trade in enumerate(accepted_trades):
        w = weights[i]
        slot = slots[i] if i < len(slots) else 0
        equity_at_entry = equity
        allocated = equity_at_entry * w
        portfolio_return = w * trade.return_pct
        equity_at_exit = equity_at_entry * (1.0 + portfolio_return)
        equity = equity_at_exit
        holding_days = (trade.exit_date - trade.entry_date).days

        enriched.append(EnrichedTrade(
            trade=trade,
            slot=slot,
            position_weight=w,
            allocated_capital_at_entry=allocated,
            portfolio_equity_at_entry=equity_at_entry,
            portfolio_equity_at_exit=equity_at_exit,
            holding_days=holding_days,
        ))
        equity_curve.append(equity)
        equity_dates.append(trade.exit_date)

    if not equity_dates and accepted_trades:
        equity_dates = [accepted_trades[0].entry_date]
    return enriched, equity_curve, equity_dates


def build_equity_curve(
    enriched_trades: List[EnrichedTrade],
    initial_equity: float = 1.0,
) -> Tuple[List[float], List[pd.Timestamp]]:
    """Zenginleştirilmiş trade listesinden equity curve ve tarih listesi üretir."""
    if not enriched_trades:
        return [initial_equity], []
    equity = initial_equity
    curve: List[float] = [equity]
    dates: List[pd.Timestamp] = []
    for et in enriched_trades:
        curve.append(et.portfolio_equity_at_exit)
        dates.append(et.trade.exit_date)
        equity = et.portfolio_equity_at_exit
    return curve, dates


def compute_portfolio_metrics(
    enriched_trades: List[EnrichedTrade],
    equity_curve: List[float],
    initial_equity: float = 1.0,
) -> PortfolioResult:
    """Portföy seviyesinde metrikleri hesaplar. cumulative_return equity curve'den türetilir."""
    result = PortfolioResult()
    if not enriched_trades or not equity_curve:
        result.total_trades = 0
        return result

    result.enriched_trades = enriched_trades
    result.equity_curve = equity_curve
    result.total_trades = len(enriched_trades)
    returns = [et.trade.return_pct for et in enriched_trades]
    result.win_rate = float((np.array(returns) > 0).sum() / len(returns))
    result.average_return_per_trade = float(np.mean(returns))
    result.cumulative_return = float(equity_curve[-1] / initial_equity - 1.0)
    result.average_holding_duration_days = float(
        np.mean([et.holding_days for et in enriched_trades])
    )
    # Basit model: aynı anda en fazla max_positions; ortalama kullanım yaklaşık
    result.average_concurrent_positions = 1.0  # slot sayısına göre daha hassas hesaplanabilir
    total_holding_days = sum(et.holding_days for et in enriched_trades)
    if equity_curve and len(equity_curve) > 1:
        # Tahmini dönem gün sayısı: ilk giriş - son çıkış
        first_entry = min(et.trade.entry_date for et in enriched_trades)
        last_exit = max(et.trade.exit_date for et in enriched_trades)
        period_days = max(1, (last_exit - first_entry).days)
        result.utilization_ratio = min(1.0, total_holding_days / period_days)
    eq_series = pd.Series(equity_curve)
    running_max = eq_series.cummax()
    dd = (eq_series - running_max) / running_max
    result.max_drawdown = float(dd.min()) if len(dd) else 0.0
    return result


def run_portfolio_simulation(
    data_by_ticker: Dict[str, pd.DataFrame],
    max_positions: int = 5,
    position_sizing: str = POSITION_SIZING_EQUAL_WEIGHT,
    fixed_position_size: Optional[float] = None,
    holding_days: Optional[int] = None,
    stop_loss: Optional[float] = None,
    strategy_mode: Optional[str] = None,
    volume_spike_multiplier: Optional[float] = None,
    exit_mode: Optional[str] = None,
    exit_lookback: Optional[int] = None,
    ranking_mode: str = "baseline",
    entry_date_start: Optional[pd.Timestamp] = None,
    entry_date_end: Optional[pd.Timestamp] = None,
    entry_date_end_exclusive: bool = False,
) -> PortfolioResult:
    """
    Veri sözlüğü ve portföy parametreleriyle tam portföy simülasyonu çalıştırır.
    entry_date_start / entry_date_end verilirse yalnızca giriş tarihi bu aralıkta
    olan aday trade'ler dikkate alınır (walk-forward / tarih dilimi desteği).
    entry_date_end_exclusive True ise üst sınır hariç: entry_date < entry_date_end.
    """
    all_trades = get_all_candidate_trades(
        data_by_ticker,
        holding_days=holding_days or BACKTEST_SETTINGS.holding_days,
        stop_loss=stop_loss or BACKTEST_SETTINGS.stop_loss,
        strategy_mode=strategy_mode or "breakout_volume_momentum_exit",
        volume_spike_multiplier=volume_spike_multiplier,
        ranking_mode=ranking_mode,
        exit_mode=exit_mode or "n_day_low_exit",
        exit_lookback=exit_lookback or EXIT_SETTINGS.exit_lookback,
    )
    if not all_trades:
        logger.warning("Portföy simülasyonu: aday trade yok.")
        return PortfolioResult()

    if entry_date_start is not None or entry_date_end is not None:
        start_ts = pd.Timestamp(entry_date_start) if entry_date_start is not None else pd.Timestamp.min
        end_ts = pd.Timestamp(entry_date_end) if entry_date_end is not None else pd.Timestamp.max
        if entry_date_end_exclusive:
            all_trades = [t for t in all_trades if start_ts <= t.entry_date < end_ts]
        else:
            all_trades = [t for t in all_trades if start_ts <= t.entry_date <= end_ts]
        if not all_trades:
            logger.warning("Portföy simülasyonu: tarih aralığında aday trade yok (entry_date_start=%s, entry_date_end=%s).", entry_date_start, entry_date_end)
            return PortfolioResult()

    sorted_trades = rank_candidates(all_trades, ranking_mode=ranking_mode)
    accepted, slots, n_open_at_entry = select_positions_for_day(
        sorted_trades, max_positions
    )
    if not accepted:
        logger.warning("Portföy simülasyonu: slot kısıtı nedeniyle kabul edilen trade yok.")
        result = PortfolioResult()
        result.total_candidate_trades = len(all_trades)
        result.skipped_trades_due_to_full_capacity = len(all_trades)
        entry_dates = [t.entry_date for t in all_trades]
        if entry_dates:
            counts = Counter(entry_dates)
            result.same_day_competing_signal_days = sum(1 for c in counts.values() if c > 1)
            result.average_signals_per_active_day = len(all_trades) / len(counts)
        return result

    weights = allocate_position_weights(
        accepted, slots, n_open_at_entry,
        position_sizing=position_sizing,
        max_positions=max_positions,
        fixed_position_size=fixed_position_size,
    )
    enriched, equity_curve, equity_dates = simulate_portfolio(
        accepted, weights, slots=slots
    )
    result = compute_portfolio_metrics(enriched, equity_curve)
    result.equity_dates = equity_dates
    result.total_candidate_trades = len(all_trades)
    result.skipped_trades_due_to_full_capacity = max(0, len(all_trades) - len(accepted))
    entry_dates = [t.entry_date for t in all_trades]
    if entry_dates:
        counts = Counter(entry_dates)
        result.same_day_competing_signal_days = sum(1 for c in counts.values() if c > 1)
        result.average_signals_per_active_day = len(all_trades) / len(counts)
    return result


def write_outputs(
    result: PortfolioResult,
    output_dir: Path,
    trade_log_path: Optional[Path] = None,
    equity_curve_path: Optional[Path] = None,
) -> None:
    """Zenginleştirilmiş trade log ve equity curve CSV yazar."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if trade_log_path is None:
        trade_log_path = output_dir / "trade_log.csv"
    if equity_curve_path is None:
        equity_curve_path = output_dir / "equity_curve.csv"

    if result.enriched_trades:
        rows = []
        for et in result.enriched_trades:
            t = et.trade
            rows.append({
                "ticker": t.ticker,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "return_pct": t.return_pct,
                "holding_days": et.holding_days,
                "exit_reason": t.exit_reason,
                "position_weight": et.position_weight,
                "allocated_capital_at_entry": et.allocated_capital_at_entry,
                "portfolio_equity_at_entry": et.portfolio_equity_at_entry,
                "portfolio_equity_at_exit": et.portfolio_equity_at_exit,
                "score_at_entry": t.score_at_entry,
                "portfolio_slot": et.slot,
            })
        pd.DataFrame(rows).to_csv(trade_log_path, index=False)
        logger.info("Portföy trade log yazıldı: %s", trade_log_path)

    if result.equity_curve and result.enriched_trades:
        dates_eq = [result.enriched_trades[0].trade.entry_date.strftime("%Y-%m-%d")]
        dates_eq += [d.strftime("%Y-%m-%d") for d in result.equity_dates]
        df_eq = pd.DataFrame({
            "date": dates_eq,
            "equity": result.equity_curve,
        })
        df_eq.to_csv(equity_curve_path, index=False)
        logger.info("Equity curve yazıldı: %s", equity_curve_path)
    elif result.equity_curve:
        pd.DataFrame({"date": [], "equity": []}).to_csv(equity_curve_path, index=False)
