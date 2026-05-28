# -*- coding: utf-8 -*-
"""
Parametre stabilite testi (one-factor-at-a-time).

Stratejinin edge'inin tek bir parametre noktasına mı bağlı olduğunu yoksa
komşu parametrelerde de korunup korunmadığını test eder.
Overfitting ve parametre robustness değerlendirilir.
Mevcut backtest / sinyal / exit mantığına dokunulmaz.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

logger = logging.getLogger(__name__)

# Base konfigürasyon (prompt ile uyumlu)
STRATEGY_MODE = "breakout_volume_momentum_exit"
EXIT_MODE = "n_day_low_exit"
BASE = {
    "holding_days": 20,
    "stop_loss": 0.06,
    "breakout_lookback": 20,
    "volume_spike_multiplier": 2.0,
    "exit_lookback": 20,
}

# One-factor-at-a-time grid'leri
PARAM_GRIDS: Dict[str, List[Any]] = {
    "breakout_lookback": [10, 15, 20, 25, 30, 40, 50],
    "volume_spike_multiplier": [1.2, 1.5, 2.0, 2.5, 3.0],
    "holding_days": [10, 15, 20, 25, 30],
    "stop_loss": [0.03, 0.04, 0.05, 0.06, 0.08],
    "exit_lookback": [10, 15, 20, 25],
}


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


def _assign_stability_flag_for_group(
    df_group: pd.DataFrame,
) -> str:
    """
    Bir parametre grubu için stability_flag hesaplar.
    Komşu parametrelerde excess_vs_spy ve dd_adjusted_score benzerse robust,
    tek noktada sıçrama varsa fragile.
    """
    if df_group.empty or len(df_group) < 2:
        return "moderate"

    excess = df_group["excess_vs_spy"].astype(float)
    dd_adj = df_group["dd_adjusted_score"].astype(float)

    spread_excess = float(excess.max() - excess.min())
    std_excess = float(excess.std())
    if pd.isna(std_excess) or std_excess < 1e-10:
        std_excess = 0.0

    median_excess = float(excess.median())
    # Bir noktanın diğerlerinden belirgin şekilde ayrışması (outlier)
    rest_median = excess.drop(excess.idxmax()).median() if len(excess) > 1 else median_excess
    if pd.isna(rest_median):
        rest_median = median_excess
    max_outlier_gap = float(excess.max() - rest_median) if len(excess) > 1 else 0.0

    # Tutarlılık: düşük yayılım → robust
    if spread_excess < 0.12 and std_excess < 0.08:
        return "robust"
    # Tek noktada sıçrama: yüksek yayılım ve bir değer medyandan çok yukarıda
    if spread_excess > 0.22 and max_outlier_gap > 0.10:
        return "fragile"
    return "moderate"


def run_parameter_stability(
    ticker_file: str | Path = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    base_config: Optional[Dict[str, Any]] = None,
    param_grids: Optional[Dict[str, List[Any]]] = None,
    output_path: str | Path = "outputs/parameter_stability_results.csv",
) -> pd.DataFrame:
    """
    One-factor-at-a-time parametre stabilite testi.
    Her parametre grubu için diğerleri base'de sabitken sadece ilgili parametreyi tarar.
    """
    ticker_file = Path(ticker_file)
    if not ticker_file.exists():
        raise FileNotFoundError(f"Ticker dosyası bulunamadı: {ticker_file}")

    base = dict(base_config) if base_config else dict(BASE)
    grids = dict(param_grids) if param_grids else dict(PARAM_GRIDS)

    all_tickers = read_tickers_file(ticker_file)
    if not all_tickers:
        logger.warning("Ticker dosyası boş: %s", ticker_file)
        return pd.DataFrame()

    spy_return: Optional[float] = None
    try:
        spy_return = compute_spy_benchmark_return(period)
    except Exception as e:
        logger.warning("SPY benchmark hesaplanamadı: %s", e)
    spy_val = float(spy_return) if spy_return is not None else float("nan")

    base_config_ref = (
        f"holding_days={base['holding_days']}, stop_loss={base['stop_loss']}, "
        f"breakout_lookback={base['breakout_lookback']}, "
        f"volume_spike_multiplier={base['volume_spike_multiplier']}, "
        f"exit_lookback={base['exit_lookback']}"
    )

    rows: List[Dict[str, Any]] = []

    # breakout_lookback veriyi etkilediği için ayrı döngü: her değer için veri yeniden yüklenir
    for tested_value in grids["breakout_lookback"]:
        logger.info("breakout_lookback=%s", tested_value)
        data = _load_and_enrich_data_for_tickers(
            all_tickers, period, int(tested_value), strategy_mode, universe="nasdaq100"
        )
        if not data:
            logger.warning("breakout_lookback=%s için veri yok, atlanıyor.", tested_value)
            continue

        summary = run_simple_strategy_backtest(
            data,
            trade_log_path=None,
            strategy_mode=strategy_mode,
            holding_days=base["holding_days"],
            stop_loss=base["stop_loss"],
            volume_spike_multiplier=base["volume_spike_multiplier"],
            exit_mode=exit_mode,
            exit_lookback=base["exit_lookback"],
        )
        excess = summary.cumulative_return - spy_val
        dd_adj = excess - 0.5 * abs(summary.max_drawdown)
        avg_ret = summary.average_return if summary.total_trades else 0.0

        rows.append({
            "parameter_group": "breakout_lookback",
            "tested_parameter": "breakout_lookback",
            "tested_value": tested_value,
            "base_config_reference": base_config_ref,
            "total_trades": summary.total_trades,
            "win_rate": summary.win_rate,
            "cumulative_return": summary.cumulative_return,
            "max_drawdown": summary.max_drawdown,
            "spy_return": spy_val,
            "excess_vs_spy": excess,
            "average_return_per_trade": avg_ret,
            "dd_adjusted_score": dd_adj,
            "stability_flag": "",  # sonra doldurulacak
        })

    # Diğer parametreler için veriyi bir kez yükle (base breakout_lookback ile)
    data_base = _load_and_enrich_data_for_tickers(
        all_tickers, period, base["breakout_lookback"], strategy_mode, universe="nasdaq100"
    )
    if not data_base:
        logger.warning("Base veri yüklenemedi.")
    else:
        for param_name, values in grids.items():
            if param_name == "breakout_lookback":
                continue
            for tested_value in values:
                logger.info("%s=%s", param_name, tested_value)
                kwargs: Dict[str, Any] = {
                    "strategy_mode": strategy_mode,
                    "holding_days": base["holding_days"],
                    "stop_loss": base["stop_loss"],
                    "volume_spike_multiplier": base["volume_spike_multiplier"],
                    "exit_mode": exit_mode,
                    "exit_lookback": base["exit_lookback"],
                }
                kwargs[param_name] = tested_value

                summary = run_simple_strategy_backtest(
                    data_base,
                    trade_log_path=None,
                    **kwargs,
                )
                excess = summary.cumulative_return - spy_val
                dd_adj = excess - 0.5 * abs(summary.max_drawdown)
                avg_ret = summary.average_return if summary.total_trades else 0.0

                rows.append({
                    "parameter_group": param_name,
                    "tested_parameter": param_name,
                    "tested_value": tested_value,
                    "base_config_reference": base_config_ref,
                    "total_trades": summary.total_trades,
                    "win_rate": summary.win_rate,
                    "cumulative_return": summary.cumulative_return,
                    "max_drawdown": summary.max_drawdown,
                    "spy_return": spy_val,
                    "excess_vs_spy": excess,
                    "average_return_per_trade": avg_ret,
                    "dd_adjusted_score": dd_adj,
                    "stability_flag": "",
                })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # stability_flag: parametre grubu bazında atanır
    for group in df["parameter_group"].unique():
        mask = df["parameter_group"] == group
        flag = _assign_stability_flag_for_group(df.loc[mask])
        df.loc[mask, "stability_flag"] = flag

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Parametre stabilite sonuçları kaydedildi: %s (%d satır)", out, len(df))
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parametre stabilite testi (one-factor-at-a-time): edge tek noktaya mı bağlı?",
    )
    parser.add_argument(
        "--ticker-file",
        type=str,
        default="data/tickers_nasdaq100.txt",
        help="Ticker listesi (örn. NASDAQ100).",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="5y",
        help="Backtest periyodu.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/parameter_stability_results.csv",
        help="Çıktı CSV yolu.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    run_parameter_stability(
        ticker_file=args.ticker_file,
        period=args.period,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
