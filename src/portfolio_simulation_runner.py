# -*- coding: utf-8 -*-
"""
V1 Portföy simülasyon koşucusu.
Mevcut run_portfolio_backtest kullanarak period × max_positions ızgarasında
portföy deneyleri çalıştırır; özet CSV ve isteğe bağlı equity curve dosyaları üretir.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .backtest import run_portfolio_backtest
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


logger = logging.getLogger(__name__)


def _load_and_enrich_data(
    ticker_file: str | Path,
    period: str,
    breakout_lookback: int,
    strategy_mode: str,
) -> Dict[str, pd.DataFrame]:
    """
    Ticker dosyasını okuyup veriyi data store'dan yükler ve strateji moduna göre zenginleştirir.
    """
    tickers = read_tickers_file(ticker_file)
    universe = "nasdaq100" if "nasdaq100" in str(ticker_file).lower() else "sp500" if "sp500" in str(ticker_file).lower() else "nasdaq100"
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


def _ticker_file_basename_label(ticker_file: str | Path) -> str:
    """Örn. data/tickers_semiconductors.txt -> semis."""
    stem = Path(ticker_file).stem
    if "semiconductor" in stem.lower():
        return "semis"
    if "spy" in stem.lower() or "ticker" in stem.lower():
        return stem.replace("tickers_", "")[:8]
    return stem[:10]


def _average_concurrent_positions_and_utilization(
    trade_log_path: Path,
    max_positions: int,
) -> tuple[float, float]:
    """
    portfolio_trade_log CSV'den entry_date, exit_date okuyup ortalama eşzamanlı
    pozisyon sayısı ve utilization (açık_slot / max_positions) ortalamasını hesaplar.
    """
    if not trade_log_path.exists():
        return float("nan"), float("nan")
    try:
        df = pd.read_csv(trade_log_path)
    except Exception:  # pylint: disable=broad-except
        return float("nan"), float("nan")
    if df.empty or "entry_date" not in df.columns or "exit_date" not in df.columns:
        return float("nan"), float("nan")
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    all_dates = pd.date_range(
        start=df["entry_date"].min(),
        end=df["exit_date"].max(),
        freq="D",
    )
    open_count = pd.Series(0, index=all_dates)
    for _, row in df.iterrows():
        mask = (all_dates >= row["entry_date"]) & (all_dates <= row["exit_date"])
        open_count.loc[mask] += 1
    avg_open = float(open_count.mean())
    utilization = avg_open / max_positions if max_positions > 0 else float("nan")
    return avg_open, utilization


def run(
    ticker_file: str | Path,
    periods: List[str],
    strategy_mode: str,
    holding_days: int,
    stop_loss: float,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    max_positions_list: List[int],
    output_path: str | Path,
    curves_dir: str | Path | None = None,
    ranking_modes_list: Optional[List[str]] = None,
    exit_mode: Optional[str] = None,
    atr_period: Optional[int] = None,
    atr_multiplier: Optional[float] = None,
    exit_lookback: Optional[int] = None,
    take_profit_pct: Optional[float] = None,
) -> None:
    """
    Her (period, max_positions, ranking_mode) için run_portfolio_backtest çağırır;
    validation CSV'den skipped/holding/same_day okur; SPY getirisi hesaplar;
    özet CSV ve isteğe bağlı equity curve dosyalarını yazar.
    ranking_modes_list verilmezse ["baseline"] kullanılır (geriye dönük uyumluluk).
    """
    from .scoring import RANKING_MODES

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    label_prefix = _ticker_file_basename_label(ticker_file)
    ranking_modes = list(ranking_modes_list) if ranking_modes_list else ["baseline"]

    rows: List[Dict] = []

    for period in periods:
        logger.info("Period yükleniyor: %s", period)
        data_with_indicators = _load_and_enrich_data(
            ticker_file=ticker_file,
            period=period,
            breakout_lookback=breakout_lookback,
            strategy_mode=strategy_mode,
        )
        if not data_with_indicators:
            logger.warning("Period %s için veri yok, atlanıyor.", period)
            for rank_mode in ranking_modes:
                rmode = (rank_mode or "baseline").strip().lower()
                if rmode not in RANKING_MODES:
                    rmode = "baseline"
                for max_pos in max_positions_list:
                    rows.append({
                        "ranking_mode": rmode,
                        "exit_mode": None,
                        "atr_period": None,
                        "atr_multiplier": None,
                        "exit_lookback": None,
                        "take_profit_pct": None,
                        "ticker_file": str(ticker_file),
                        "period": period,
                        "strategy_mode": strategy_mode,
                        "holding_days": holding_days,
                        "stop_loss": stop_loss,
                        "breakout_lookback": breakout_lookback,
                        "volume_spike_multiplier": volume_spike_multiplier,
                        "max_positions": max_pos,
                        "total_trades": 0,
                        "skipped_trades_due_to_full_capacity": 0,
                        "win_rate": 0.0,
                        "cumulative_return": 0.0,
                        "max_drawdown": 0.0,
                        "spy_return": float("nan"),
                        "excess_vs_spy": float("nan"),
                        "average_holding_duration_days": float("nan"),
                        "same_day_competing_signals_days": 0,
                        "average_concurrent_positions": float("nan"),
                        "utilization_ratio": float("nan"),
                    })
            continue

        spy_return = compute_spy_benchmark_return(period)
        if spy_return is None:
            spy_return = float("nan")

        base_artifacts_dir = Path(curves_dir) if curves_dir else (output_path.parent / "portfolio_curves")
        base_artifacts_dir.mkdir(parents=True, exist_ok=True)

        for rank_mode in ranking_modes:
            rmode = (rank_mode or "baseline").strip().lower()
            if rmode not in RANKING_MODES:
                logger.warning("Bilinmeyen ranking_mode '%s', baseline kullanılıyor.", rank_mode)
                rmode = "baseline"
            for max_pos in max_positions_list:
                curve_label = f"{label_prefix}_{period}_n{max_pos}_{rmode}"
                trade_log_file = base_artifacts_dir / f"{curve_label}_log.csv"
                validation_path = base_artifacts_dir / "portfolio_validation.csv"
                equity_curve_file = base_artifacts_dir / f"{curve_label}_equity_curve.csv" if curves_dir else None

                summary = run_portfolio_backtest(
                    data_by_ticker=data_with_indicators,
                    holding_days=holding_days,
                    stop_loss=stop_loss,
                    max_positions=max_pos,
                    strategy_mode=strategy_mode,
                    trade_log_path=trade_log_file,
                    volume_spike_multiplier=volume_spike_multiplier,
                    equity_curve_path=equity_curve_file,
                    ranking_mode=rmode,
                    exit_mode=exit_mode,
                    atr_period=atr_period,
                    atr_multiplier=atr_multiplier,
                    exit_lookback=exit_lookback,
                    take_profit_pct=take_profit_pct,
                    rng=None,
                )

                skipped = 0
                avg_holding_days = float("nan")
                same_day_competing = 0
                if validation_path and validation_path.exists():
                    try:
                        val_df = pd.read_csv(validation_path)
                        if not val_df.empty:
                            skipped = int(val_df.get("skipped_trades_due_to_full_capacity", 0).iloc[0])
                            avg_holding_days = float(val_df.get("average_holding_duration_days", float("nan")).iloc[0])
                            same_day_competing = int(val_df.get("same_day_competing_signals_days", 0).iloc[0])
                    except Exception:  # pylint: disable=broad-except
                        pass

                avg_concurrent = float("nan")
                utilization = float("nan")
                if trade_log_file and trade_log_file.exists():
                    avg_concurrent, utilization = _average_concurrent_positions_and_utilization(
                        trade_log_file, max_pos
                    )

                excess = float("nan") if pd.isna(spy_return) else (summary.cumulative_return - spy_return)

                rows.append({
                    "ranking_mode": rmode,
                    "exit_mode": exit_mode,
                    "atr_period": atr_period,
                    "atr_multiplier": atr_multiplier,
                    "exit_lookback": exit_lookback,
                    "take_profit_pct": take_profit_pct,
                    "ticker_file": str(ticker_file),
                    "period": period,
                    "strategy_mode": strategy_mode,
                    "holding_days": holding_days,
                    "stop_loss": stop_loss,
                    "breakout_lookback": breakout_lookback,
                    "volume_spike_multiplier": volume_spike_multiplier,
                    "max_positions": max_pos,
                    "total_trades": summary.total_trades,
                    "skipped_trades_due_to_full_capacity": skipped,
                    "win_rate": summary.win_rate,
                    "cumulative_return": summary.cumulative_return,
                    "max_drawdown": summary.max_drawdown,
                    "spy_return": spy_return,
                    "excess_vs_spy": excess,
                    "average_holding_duration_days": avg_holding_days,
                    "same_day_competing_signals_days": same_day_competing,
                    "average_concurrent_positions": avg_concurrent,
                    "utilization_ratio": utilization,
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_path, index=False)
    logger.info("Portföy simülasyon özeti kaydedildi: %s (%d satır)", output_path, len(rows))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V1 portföy simülasyonu: period × max_positions ızgarasında run_portfolio_backtest çalıştırır."
    )
    parser.add_argument("--ticker-file", type=str, required=True, help="Ticker listesi dosyası (örn. data/tickers_semiconductors.txt)")
    parser.add_argument("--periods", nargs="+", required=True, help="Örn. 3y 5y")
    parser.add_argument("--strategy-mode", type=str, required=True, help="Strateji modu (örn. breakout_volume_momentum_exit)")
    parser.add_argument("--holding-days", type=int, required=True, help="Elde tutma günü")
    parser.add_argument("--stop-loss", type=float, required=True, help="Stop-loss oranı (örn. 0.06)")
    parser.add_argument("--breakout-lookback", type=int, required=True, help="Breakout lookback (örn. 20)")
    parser.add_argument("--volume-spike-multiplier", type=float, required=True, help="Hacim çarpanı (örn. 1.5)")
    parser.add_argument("--max-positions", nargs="+", type=int, required=True, help="Örn. 3 5 10")
    parser.add_argument(
        "--ranking-modes",
        nargs="*",
        type=str,
        default=None,
        help="Sinyal sıralama modları (örn. baseline breakout_strength volume_weighted composite). Verilmezse yalnızca baseline.",
    )
    parser.add_argument("--output", type=str, required=True, help="Özet CSV çıktı yolu (örn. outputs/experiments/portfolio_simulation_semis_results.csv)")
    parser.add_argument(
        "--curves-dir",
        type=str,
        default=None,
        help="Equity curve CSV'lerinin yazılacağı klasör (örn. outputs/experiments/portfolio_curves). Boşsa yazılmaz.",
    )
    parser.add_argument("--exit-mode", type=str, default=None, help="Çıkış modu (örn. momentum_sma20, time_exit, atr_trailing). Verilmezse strateji moduna göre eski davranış.")
    parser.add_argument("--atr-period", type=int, default=None, help="ATR periyodu (atr_trailing için).")
    parser.add_argument("--atr-multiplier", type=float, default=None, help="ATR çarpanı (atr_trailing için).")
    parser.add_argument("--exit-lookback", type=int, default=None, help="N-gün low çıkışı için lookback (n_day_low_exit).")
    parser.add_argument("--take-profit-pct", type=float, default=None, help="Hedef getiri oranı (take_profit_stop_loss için, örn. 0.08).")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = _parse_args()
    run(
        ticker_file=args.ticker_file,
        periods=args.periods,
        strategy_mode=args.strategy_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        max_positions_list=args.max_positions,
        output_path=args.output,
        curves_dir=args.curves_dir,
        ranking_modes_list=args.ranking_modes if (args.ranking_modes and len(args.ranking_modes) > 0) else None,
        exit_mode=args.exit_mode,
        atr_period=args.atr_period,
        atr_multiplier=args.atr_multiplier,
        exit_lookback=args.exit_lookback,
        take_profit_pct=args.take_profit_pct,
    )


if __name__ == "__main__":
    main()
