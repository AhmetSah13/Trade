# -*- coding: utf-8 -*-
"""
Portfolio Backtest Runner.

Portföy inşası katmanıyla (max_positions, position_sizing) backtest çalıştırır;
deney çıktılarını (metadata, summary, trade_log, equity_curve) yazar.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .data_pipeline.market_data_store import (
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .experiment_runner import (
    _enrich_data_with_alpha_pead_v1_regime,
    _enrich_data_with_alpha_v1_filters,
    _enrich_data_with_smh_cycle,
    _enrich_data_with_smh_sma50,
    _enrich_data_with_spy_sma200,
)
from .indicators import enrich_with_indicators
from .main import compute_spy_benchmark_return
from .portfolio_construction import (
    POSITION_SIZING_EQUAL_WEIGHT,
    run_portfolio_simulation,
    write_outputs,
)
from .utils import read_tickers_file, setup_logging
from config.settings import EXIT_SETTINGS

logger = logging.getLogger(__name__)


def _universe_from_ticker_file(ticker_file: str | Path) -> str:
    """Ticker dosya yolundan evren adını çıkarır (örn. tickers_nasdaq100.txt -> nasdaq100)."""
    path_str = str(ticker_file).lower()
    if "nasdaq100" in path_str:
        return "nasdaq100"
    if "sp500" in path_str:
        return "sp500"
    return "nasdaq100"


def load_strategy_data_from_store(
    ticker_file: str | Path,
    universe: str = "nasdaq100",
    period: str = "5y",
    breakout_lookback: int = 20,
) -> Dict[str, pd.DataFrame]:
    """
    Veriyi data pipeline store'dan yükleyip indikatörlerle zenginleştirir.
    load_strategy_data ile aynı format; universe açıkça verilir.
    """
    path = Path(ticker_file)
    if not path.exists():
        raise FileNotFoundError(f"Ticker dosyası bulunamadı: {path}")
    tickers = read_tickers_file(path)
    if not tickers:
        logger.warning("Ticker listesi boş: %s", path)
        return {}

    start_date, end_date = period_to_date_range(period)
    data = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)
    out: Dict[str, pd.DataFrame] = {}
    for t, df in data.items():
        if df is None or df.empty:
            continue
        df = _dataframe_to_datetime_index(df)
        out[t] = enrich_with_indicators(df, breakout_lookback=breakout_lookback)
    if len(out) < len(tickers):
        logger.info("Store'dan yüklendi: %d/%d ticker (universe=%s)", len(out), len(tickers), universe)
    return out


def load_strategy_data(
    ticker_file: str | Path,
    period: str = "5y",
    strategy_mode: str = "breakout_volume_momentum_exit",
    breakout_lookback: int = 20,
    volume_spike_multiplier: float = 2.0,
) -> Dict[str, pd.DataFrame]:
    """
    Ticker dosyasından veriyi data store'dan yükleyip indikatörlerle zenginleştirir.
    Tek kaynak: data/market_data/<universe>/.
    """
    path = Path(ticker_file)
    if not path.exists():
        raise FileNotFoundError(f"Ticker dosyası bulunamadı: {path}")
    tickers = read_tickers_file(path)
    if not tickers:
        logger.warning("Ticker listesi boş: %s", path)
        return {}

    universe = _universe_from_ticker_file(ticker_file)
    start_date, end_date = period_to_date_range(period)
    data = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)
    out: Dict[str, pd.DataFrame] = {}
    for t, df in data.items():
        if df is None or df.empty:
            continue
        df = _dataframe_to_datetime_index(df)
        out[t] = enrich_with_indicators(df, breakout_lookback=breakout_lookback)

    mode = (strategy_mode or "").strip().lower()
    if out and mode in ("breakout_volume_semis_cycle", "breakout_volume_momentum_exit_semis_cycle"):
        _enrich_data_with_smh_cycle(out, period, provider=None)
    if out and mode == "breakout_volume_momentum_exit_smh50":
        _enrich_data_with_smh_sma50(out, period, provider=None)
    if out and mode == "breakout_volume_momentum_exit_spy200":
        _enrich_data_with_spy_sma200(out, period, provider=None)
    if out and mode == "breakout_volume_momentum_exit_alpha_v1":
        _enrich_data_with_alpha_v1_filters(out, period, provider=None)
    if out and mode == "alpha_pead_v1":
        _enrich_data_with_alpha_pead_v1_regime(out, period, provider=None)
    return out


def run(
    ticker_file: str | Path = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    max_positions: int = 5,
    position_sizing: str = POSITION_SIZING_EQUAL_WEIGHT,
    fixed_position_size: Optional[float] = None,
    output_dir: str | Path = "outputs/experiments/portfolio_test_nasdaq100",
    strategy_mode: str = "breakout_volume_momentum_exit",
    exit_mode: str = "n_day_low_exit",
    holding_days: int = 20,
    stop_loss: float = 0.06,
    breakout_lookback: int = 20,
    volume_spike_multiplier: float = 2.0,
    exit_lookback: int = 20,
) -> Dict[str, Any]:
    """
    Portföy backtest çalıştırır; metadata, summary, trade_log, equity_curve yazar.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_strategy_data(
        ticker_file,
        period=period,
        strategy_mode=strategy_mode,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
    )
    if not data:
        raise ValueError("Yüklenecek veri yok.")

    result = run_portfolio_simulation(
        data_by_ticker=data,
        max_positions=max_positions,
        position_sizing=position_sizing,
        fixed_position_size=fixed_position_size,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback or EXIT_SETTINGS.exit_lookback,
    )

    write_outputs(
        result,
        output_dir=output_dir,
        trade_log_path=output_dir / "trade_log.csv",
        equity_curve_path=output_dir / "equity_curve.csv",
    )

    spy_return = compute_spy_benchmark_return(period)
    spy_val = float(spy_return) if spy_return is not None else float("nan")
    excess = result.cumulative_return - spy_val if not (pd.isna(spy_val)) else float("nan")

    experiment_name = output_dir.name
    summary_record = {
        "experiment_name": experiment_name,
        "ticker_file": str(ticker_file),
        "period": period,
        "strategy_mode": strategy_mode,
        "exit_mode": exit_mode,
        "holding_days": holding_days,
        "stop_loss": stop_loss,
        "breakout_lookback": breakout_lookback,
        "volume_spike_multiplier": volume_spike_multiplier,
        "exit_lookback": exit_lookback,
        "max_positions": max_positions,
        "position_sizing": position_sizing,
        "fixed_position_size": fixed_position_size,
        "total_trades": result.total_trades,
        "win_rate": result.win_rate,
        "cumulative_return": result.cumulative_return,
        "max_drawdown": result.max_drawdown,
        "average_return_per_trade": result.average_return_per_trade,
        "average_holding_duration_days": result.average_holding_duration_days,
        "average_concurrent_positions": result.average_concurrent_positions,
        "utilization_ratio": result.utilization_ratio,
        "spy_return": spy_val,
        "excess_vs_spy": excess,
        "run_directory": str(output_dir),
    }

    summary_csv = output_dir / "summary.csv"
    summary_json = output_dir / "summary.json"
    pd.DataFrame([summary_record]).to_csv(summary_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_record, f, ensure_ascii=False, indent=2)

    metadata = {
        "experiment_name": experiment_name,
        "ticker_file": str(ticker_file),
        "period": period,
        "strategy_mode": strategy_mode,
        "exit_mode": exit_mode,
        "holding_days": holding_days,
        "stop_loss": stop_loss,
        "breakout_lookback": breakout_lookback,
        "volume_spike_multiplier": volume_spike_multiplier,
        "exit_lookback": exit_lookback,
        "max_positions": max_positions,
        "position_sizing": position_sizing,
        "fixed_position_size": fixed_position_size,
        "run_directory": str(output_dir),
    }
    meta_path = output_dir / "metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("Portföy backtest tamamlandı: %s", output_dir)
    return summary_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Portföy inşası ile backtest çalıştırır (max_positions, position_sizing).",
    )
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--position-sizing", type=str, default=POSITION_SIZING_EQUAL_WEIGHT,
                        choices=["equal_weight", "equal_weight_active", "fixed_fraction"])
    parser.add_argument("--fixed-position-size", type=float, default=None,
                        help="fixed_fraction modunda kullanılacak ağırlık (örn. 0.10)")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/portfolio_test_nasdaq100")
    parser.add_argument("--strategy-mode", type=str, default="breakout_volume_momentum_exit")
    parser.add_argument("--holding-days", type=int, default=20)
    parser.add_argument("--stop-loss", type=float, default=0.06)
    parser.add_argument("--breakout-lookback", type=int, default=20)
    parser.add_argument("--volume-spike-multiplier", type=float, default=2.0)
    parser.add_argument("--exit-lookback", type=int, default=20)
    parser.add_argument("--exit-mode", type=str, default="n_day_low_exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    run(
        ticker_file=args.ticker_file,
        period=args.period,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        fixed_position_size=args.fixed_position_size,
        output_dir=args.output_dir,
        strategy_mode=args.strategy_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        exit_lookback=args.exit_lookback,
        exit_mode=args.exit_mode,
    )


if __name__ == "__main__":
    main()
