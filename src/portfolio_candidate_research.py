from __future__ import annotations

# -*- coding: utf-8 -*-
"""
Portföy düzeyinde aday exit konfigürasyonu araştırması.

Amaç: exit research ve signal decay sonuçlarına göre seçilen birkaç güçlü
konfigürasyonu, gerçekçi çoklu-pozisyon portföy backtest’i ile kıyaslamak.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from config.settings import EXIT_SETTINGS
from .backtest import run_portfolio_backtest
from .main import compute_spy_benchmark_return
from .portfolio_simulation_runner import (
    _average_concurrent_positions_and_utilization,
    _load_and_enrich_data,
)
from .scoring import RANKING_MODES
from .utils import setup_logging


logger = logging.getLogger(__name__)


# Aday strateji konfigürasyonları (single-position exit research’ten gelenler)
PORTFOLIO_CANDIDATES: List[Dict[str, object]] = [
    {
        "name": "hd10_momentum_sma20",
        "holding_days": 10,
        "exit_mode": "momentum_sma20",
        "atr_multiplier": None,
        "exit_lookback": None,
    },
    {
        "name": "hd20_ndaylow20",
        "holding_days": 20,
        "exit_mode": "n_day_low_exit",
        "atr_multiplier": None,
        "exit_lookback": 20,
    },
    {
        "name": "hd30_ndaylow20",
        "holding_days": 30,
        "exit_mode": "n_day_low_exit",
        "atr_multiplier": None,
        "exit_lookback": 20,
    },
    {
        "name": "hd30_atr4",
        "holding_days": 30,
        "exit_mode": "atr_trailing",
        "atr_multiplier": 4.0,
        "exit_lookback": None,
    },
]


def run_portfolio_candidate_research(
    ticker_file: str | Path,
    period: str,
    strategy_mode: str,
    stop_loss: float,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Aday konfigürasyonları için portföy backtestlerini çalıştırır.
    Her kombinasyon: candidate × max_positions × ranking_mode (score temelli ve bir alternatif).
    """
    ticker_file = Path(ticker_file)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data_with_indicators = _load_and_enrich_data(
        ticker_file=ticker_file,
        period=period,
        breakout_lookback=breakout_lookback,
        strategy_mode=strategy_mode,
    )
    if not data_with_indicators:
        logger.warning("Veri yüklenemedi veya boş, analiz atlanıyor.")
        return pd.DataFrame()

    spy_return = compute_spy_benchmark_return(period)
    if spy_return is None:
        spy_return = float("nan")

    max_positions_list = [1, 3, 5]
    # İki ranking modu: baseline (score_at_entry) ve breakout_strength (daha sinyal-gücü ağırlıklı).
    ranking_modes = ["baseline", "breakout_strength"]

    base_artifacts_dir = output_path.parent / "portfolio_candidate_logs"
    base_artifacts_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []

    for cand in PORTFOLIO_CANDIDATES:
        name = str(cand["name"])
        holding_days = int(cand["holding_days"])
        exit_mode = str(cand["exit_mode"])
        atr_multiplier = cand.get("atr_multiplier")
        exit_lookback = cand.get("exit_lookback")

        for rank_mode in ranking_modes:
            rmode = (rank_mode or "baseline").strip().lower()
            if rmode not in RANKING_MODES:
                logger.warning("Bilinmeyen ranking_mode '%s', baseline kullanılıyor.", rank_mode)
                rmode = "baseline"

            for max_pos in max_positions_list:
                curve_label = f"{name}_{period}_n{max_pos}_{rmode}"
                trade_log_file = base_artifacts_dir / f"{curve_label}_log.csv"
                validation_path = trade_log_file.with_name("portfolio_validation.csv")

                summary = run_portfolio_backtest(
                    data_by_ticker=data_with_indicators,
                    holding_days=holding_days,
                    stop_loss=stop_loss,
                    max_positions=max_pos,
                    strategy_mode=strategy_mode,
                    trade_log_path=trade_log_file,
                    volume_spike_multiplier=volume_spike_multiplier,
                    ranking_mode=rmode,
                    exit_mode=exit_mode,
                    atr_period=EXIT_SETTINGS.atr_period,
                    atr_multiplier=atr_multiplier if atr_multiplier is not None else EXIT_SETTINGS.atr_multiplier,
                    exit_lookback=exit_lookback if exit_lookback is not None else EXIT_SETTINGS.exit_lookback,
                    take_profit_pct=None,
                    rng=None,
                )

                skipped = 0
                avg_holding_days = float("nan")
                same_day_competing = 0
                if validation_path.exists():
                    try:
                        val_df = pd.read_csv(validation_path)
                        if not val_df.empty:
                            skipped = int(val_df.get("skipped_trades_due_to_full_capacity", 0).iloc[0])
                            avg_holding_days = float(
                                val_df.get("average_holding_duration_days", float("nan")).iloc[0]
                            )
                            same_day_competing = int(
                                val_df.get("same_day_competing_signals_days", 0).iloc[0]
                            )
                    except Exception:  # pylint: disable=broad-except
                        pass

                avg_concurrent = float("nan")
                utilization = float("nan")
                if trade_log_file.exists():
                    avg_concurrent, utilization = _average_concurrent_positions_and_utilization(
                        trade_log_file, max_pos
                    )

                excess = float("nan") if pd.isna(spy_return) else (summary.cumulative_return - spy_return)

                strategy_name = f"{strategy_mode}_h{holding_days}_{exit_mode}"

                rows.append(
                    {
                        "strategy_name": strategy_name,
                        "ticker_file": str(ticker_file),
                        "period": period,
                        "exit_mode": exit_mode,
                        "holding_days": holding_days,
                        "max_positions": max_pos,
                        "ranking_mode": rmode,
                        "total_trades": summary.total_trades,
                        "win_rate": summary.win_rate,
                        "cumulative_return": summary.cumulative_return,
                        "max_drawdown": summary.max_drawdown,
                        "spy_return": spy_return,
                        "excess_vs_spy": excess,
                        "average_holding_duration_days": avg_holding_days,
                        "average_concurrent_positions": avg_concurrent,
                        "utilization_ratio": utilization,
                        "skipped_trades_due_to_full_capacity": skipped,
                        "same_day_competing_signals_days": same_day_competing,
                    }
                )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_path, index=False)
    logger.info("Portföy aday karşılaştırma CSV yazıldı: %s (%d satır)", output_path, len(out_df))
    return out_df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aday exit konfigürasyonları için portföy backtest karşılaştırması üretir."
    )
    parser.add_argument(
        "--ticker-file",
        type=str,
        required=True,
        help="Ticker listesi dosyası (örn. data/tickers_semiconductors.txt)",
    )
    parser.add_argument("--period", type=str, default="5y", help="Örn. 5y")
    parser.add_argument(
        "--strategy-mode",
        type=str,
        default="breakout_volume_momentum_exit",
        help="Strateji modu",
    )
    parser.add_argument(
        "--stop-loss",
        type=float,
        default=0.06,
        help="Stop-loss oranı (örn. 0.06)",
    )
    parser.add_argument(
        "--breakout-lookback",
        type=int,
        default=20,
        help="Breakout lookback (örn. 20)",
    )
    parser.add_argument(
        "--volume-spike-multiplier",
        type=float,
        default=1.5,
        help="Hacim çarpanı (örn. 1.5)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/portfolio_candidate_comparison.csv",
        help="Karşılaştırma CSV çıktı yolu",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    run_portfolio_candidate_research(
        ticker_file=args.ticker_file,
        period=args.period,
        strategy_mode=args.strategy_mode,
        stop_loss=args.stop_loss,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()

