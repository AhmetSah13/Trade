# -*- coding: utf-8 -*-
"""
Paper Trading Tracker.

Canonical Strategy v2 için günlük bazda open/closed pozisyon listesini ve
günlük portföy snapshot'larını üretir. Bu sürüm, backtest motorundan gelen
trade listesini kullanarak state'i her çalıştırmada deterministik biçimde
yeniden türetir (ayrı bir exit motoru yoktur).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .canonical_strategy_runner import run_canonical_strategy
from .portfolio_backtest_runner import load_strategy_data
from .structural_filter_research import (
    FilterConfig,
    _build_entry_mask_for_config,
    _build_filter_columns,
    _fetch_benchmarks,
)
from .backtest import get_all_candidate_trades
from .regime_engine import DEFAULT_OUTPUT_PATH as DEFAULT_REGIME_SERIES_PATH, filter_trades_by_regime
from .utils import setup_logging

logger = logging.getLogger(__name__)


def _resolve_effective_date(
    data_by_ticker: Dict[str, pd.DataFrame],
    as_of_date: str | None,
) -> pd.Timestamp:
    """Verilen tarih veya veri setindeki son tarihi efektif tarih olarak döndürür."""
    any_df = next(iter(data_by_ticker.values()))
    dates = any_df.index.sort_values().unique()
    if as_of_date is None:
        return pd.Timestamp(dates[-1])
    target = pd.Timestamp(as_of_date)
    prev = dates[dates <= target]
    if len(prev) == 0:
        raise ValueError(f"Veri başlangıcından önce tarih istendi: {as_of_date}")
    return pd.Timestamp(prev[-1])


def _compute_open_and_closed_trades(
    data_with_filters: Dict[str, pd.DataFrame],
    cfg: FilterConfig,
    effective_date: pd.Timestamp,
    holding_days: int,
    stop_loss: float,
    strategy_mode: str,
    volume_spike_multiplier: float,
    exit_mode: str,
    exit_lookback: int,
    regime_series_path: Optional[Path] = None,
) -> Tuple[List[Any], List[Any]]:
    """Backtest trade listesinden effective_date'e göre open/closed set'lerini çıkarır."""
    all_trades = get_all_candidate_trades(
        data_with_filters,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        ranking_mode="combined_score",
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
    )
    if all_trades and cfg.market_regime in ("bullish_only", "neutral_and_bullish"):
        path = regime_series_path or DEFAULT_REGIME_SERIES_PATH
        all_trades = filter_trades_by_regime(all_trades, path, cfg.market_regime)
    if not all_trades:
        return [], []

    # Filtre maskeleri
    entry_masks: Dict[str, pd.Series] = {}
    for tkr, df in data_with_filters.items():
        entry_masks[tkr] = _build_entry_mask_for_config(df, cfg)

    filtered: List[Any] = []
    for t in all_trades:
        mask = entry_masks.get(t.ticker)
        if mask is None:
            continue
        if not bool(mask.get(t.entry_date, False)):
            continue
        filtered.append(t)

    closed = [t for t in filtered if t.exit_date <= effective_date]
    open_ = [t for t in filtered if t.entry_date <= effective_date < t.exit_date]
    return open_, closed


def _write_state_files(
    state_dir: Path,
    effective_date: pd.Timestamp,
    open_trades: List[Any],
    closed_trades: List[Any],
) -> None:
    """open_positions, trade_history ve daily_portfolio_snapshot dosyalarını yazar."""
    state_dir.mkdir(parents=True, exist_ok=True)

    # open_positions.csv
    open_rows: List[Dict[str, Any]] = []
    for t in open_trades:
        holding_days = (effective_date - t.entry_date).days
        open_rows.append(
            {
                "ticker": t.ticker,
                "entry_date": t.entry_date,
                "entry_price": t.entry_price_effective,
                "current_date": effective_date,
                "current_price": t.entry_price_effective,  # basit: entry_price; detaylı PnL için canonical equity kullanılabilir
                "unrealized_return": 0.0,
                "holding_days_so_far": holding_days,
                "ranking_score_at_entry": t.ranking_score,
                "position_weight": 1.0 / 5.0,
                "strategy_version": "v2",
            }
        )
    open_df = pd.DataFrame(open_rows)
    open_df.to_csv(state_dir / "open_positions.csv", index=False)

    # trade_history.csv
    hist_rows: List[Dict[str, Any]] = []
    journal_path = state_dir / "paper_trading_journal.csv"
    journal_cols = [
        "date", "ticker", "entry_price", "exit_price", "position_size", "strategy_name",
        "entry_reason", "exit_reason", "return_pct", "execution_slippage", "notes",
    ]
    for t in closed_trades:
        holding_days = (t.exit_date - t.entry_date).days
        hist_rows.append(
            {
                "ticker": t.ticker,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "entry_price": t.entry_price_effective,
                "exit_price": t.exit_price_effective,
                "realized_return": t.return_pct,
                "holding_days": holding_days,
                "exit_reason": t.exit_reason,
                "ranking_score_at_entry": t.ranking_score,
                "position_weight": 1.0 / 5.0,
                "strategy_version": "v2",
            }
        )
        # Paper trading journal (append on close)
        journal_row = {
            "date": t.exit_date.strftime("%Y-%m-%d") if hasattr(t.exit_date, "strftime") else str(t.exit_date),
            "ticker": t.ticker,
            "entry_price": t.entry_price_effective,
            "exit_price": t.exit_price_effective,
            "position_size": "",
            "strategy_name": "v2",
            "entry_reason": "signal",
            "exit_reason": t.exit_reason or "",
            "return_pct": t.return_pct,
            "execution_slippage": "",
            "notes": "",
        }
        journal_df = pd.DataFrame([journal_row])
        if journal_path.exists():
            journal_df.to_csv(journal_path, mode="a", header=False, index=False, columns=journal_cols)
        else:
            state_dir.mkdir(parents=True, exist_ok=True)
            journal_df.to_csv(journal_path, index=False, columns=journal_cols)
    hist_df = pd.DataFrame(hist_rows)
    hist_df.to_csv(state_dir / "trade_history.csv", index=False)

    # daily_portfolio_snapshot.csv (append)
    snapshot_path = state_dir / "daily_portfolio_snapshot.csv"
    snapshot = {
        "date": effective_date,
        "open_positions_count": len(open_trades),
        "newly_opened_count": 0,
        "newly_closed_count": 0,
        "realized_pnl_today": 0.0,
        "unrealized_pnl_open_positions": 0.0,
        "total_closed_trades": len(hist_rows),
        "total_open_positions": len(open_trades),
        "notes": "Derived from canonical v2 trade list; PnL alanları basit placeholder.",
    }
    if snapshot_path.exists():
        snap_df = pd.read_csv(snapshot_path)
        snap_df = pd.concat([snap_df, pd.DataFrame([snapshot])], ignore_index=True)
    else:
        snap_df = pd.DataFrame([snapshot])
    snap_df.to_csv(snapshot_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Canonical Strategy v2 için basit paper trading state tracker.",
    )
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--as-of-date", type=str, default=None)
    parser.add_argument("--state-dir", type=str, default="outputs/paper_trading")
    parser.add_argument("--breakout-lookback", type=int, default=10)
    parser.add_argument("--volume-spike-multiplier", type=float, default=1.5)
    parser.add_argument("--holding-days", type=int, default=20)
    parser.add_argument("--stop-loss", type=float, default=0.06)
    parser.add_argument("--exit-lookback", type=int, default=20)
    parser.add_argument("--reset-state", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    state_dir = Path(args.state_dir)
    if args.reset_state and state_dir.exists():
        for name in [
            "open_positions.csv", "trade_history.csv", "daily_portfolio_snapshot.csv",
            "latest_signals.csv", "latest_actions.csv",
            "portfolio_state.csv", "daily_equity_curve.csv", "position_pnl_snapshot.csv",
        ]:
            p = state_dir / name
            if p.exists():
                p.unlink()
        logger.info("Paper trading state sıfırlandı: %s", state_dir)

    # Veri ve indikatörler (canonical v2 ile uyumlu)
    data = load_strategy_data(
        args.ticker_file,
        period=args.period,
        strategy_mode="breakout_volume_momentum_exit",
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
    )
    if not data:
        logger.error("Paper trading: veri yüklenemedi.")
        return

    spy_df, qqq_df = _fetch_benchmarks(args.period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)

    try:
        effective_date = _resolve_effective_date(data_with_filters, args.as_of_date)
    except ValueError as exc:
        logger.error("Paper trading: efektif tarih belirlenemedi: %s", exc)
        return

    cfg = FilterConfig(
        market_regime="qqq_above_sma200",
        relative_strength="rs_6m_positive",
        trend_quality="none",
    )

    open_trades, closed_trades = _compute_open_and_closed_trades(
        data_with_filters=data_with_filters,
        cfg=cfg,
        effective_date=effective_date,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        strategy_mode="breakout_volume_momentum_exit",
        volume_spike_multiplier=args.volume_spike_multiplier,
        exit_mode="n_day_low_exit",
        exit_lookback=args.exit_lookback,
    )

    _write_state_files(
        state_dir=state_dir,
        effective_date=effective_date,
        open_trades=open_trades,
        closed_trades=closed_trades,
    )

    logger.info(
        "Paper trading state güncellendi (date=%s, open=%d, closed=%d).",
        effective_date.date(),
        len(open_trades),
        len(closed_trades),
    )


if __name__ == "__main__":
    main()

