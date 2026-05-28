# -*- coding: utf-8 -*-
"""
Research Platform (Phase 4).

Parametre taramaları, walk-forward testleri ve strateji karşılaştırmaları için
mevcut simülasyon motorunu kullanan araştırma çerçevesi.
Mantığı çoğaltmaz; mevcut bileşenleri çağırır.
"""

from __future__ import annotations

import itertools
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .canonical_strategy_runner import run_canonical_strategy
from .walk_forward_validation import run_walk_forward_validation
from .experiment_registry import (
    PIPELINE_MODE_PARAMETER_SWEEP,
    PIPELINE_MODE_STRATEGY_COMPARISON,
    PIPELINE_MODE_WALK_FORWARD,
    register_experiment,
)

logger = logging.getLogger(__name__)

# Varsayılan çıktı dizini
DEFAULT_RESEARCH_OUTPUT_DIR = Path("outputs/research_results")

# Metrik kolonları (deney satırında tutulacak)
METRIC_COLUMNS = [
    "total_trades",
    "win_rate",
    "cumulative_return",
    "max_drawdown",
    "average_trade_return",
    "equity_final",
    "average_holding_days",
    "utilization_ratio",
    "excess_vs_spy",
    "sharpe_like_ratio",
]


def generate_parameter_grid(param_dict: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """
    Parametre sözlüğünden Kartezyen çarpım ile tüm kombinasyonları üretir.
    Örnek: {"breakout_lookback": [20, 50], "volume_spike_multiplier": [1.5, 2.0]}
    -> [{"breakout_lookback": 20, "volume_spike_multiplier": 1.5}, ...]
    """
    if not param_dict:
        return [{}]
    keys = list(param_dict.keys())
    values = list(param_dict.values())
    grids = list(itertools.product(*values))
    return [dict(zip(keys, row)) for row in grids]


def _merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """base üzerine override'ı uygular; base değişmez."""
    out = dict(base)
    out.update(override)
    return out


def _extract_metrics_from_summary(summary_record: Dict[str, Any]) -> Dict[str, Any]:
    """canonical_strategy / portfolio backtest özetinden metrikleri alır."""
    avg_ret = summary_record.get("average_return_per_trade")
    if avg_ret is None:
        avg_ret = summary_record.get("average_trade_return")
    equity_final = summary_record.get("equity_final")
    if equity_final is None and "cumulative_return" in summary_record:
        try:
            cr = float(summary_record["cumulative_return"])
            equity_final = 100_000.0 * (1.0 + cr) if not (isinstance(cr, float) and pd.isna(cr)) else None
        except (TypeError, ValueError):
            equity_final = None
    avg_holding = summary_record.get("average_holding_duration_days")
    if avg_holding is None:
        avg_holding = summary_record.get("average_holding_days")
    sharpe = summary_record.get("sharpe_like_ratio")
    return {
        "total_trades": summary_record.get("total_trades"),
        "win_rate": summary_record.get("win_rate"),
        "cumulative_return": summary_record.get("cumulative_return"),
        "max_drawdown": summary_record.get("max_drawdown"),
        "average_trade_return": avg_ret,
        "equity_final": equity_final,
        "average_holding_days": avg_holding,
        "utilization_ratio": summary_record.get("utilization_ratio"),
        "excess_vs_spy": summary_record.get("excess_vs_spy"),
        "sharpe_like_ratio": sharpe,
    }


def run_single_experiment(
    config: Dict[str, Any],
    output_base_dir: Optional[Path] = None,
    experiment_runner: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Tek bir deney çalıştırır; mevcut run_canonical_strategy kullanır.
    config: ticker_file, period, strategy parametreleri (breakout_lookback, volume_spike_multiplier,
    holding_days, stop_loss, max_positions, sizing_mode vb.).
    Döndürür: experiment_id, timestamp, parameter_json, strategy_name + metrikler.
    """
    output_base_dir = output_base_dir or DEFAULT_RESEARCH_OUTPUT_DIR
    output_base_dir = Path(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    experiment_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now(timezone.utc).isoformat()
    strategy_name = config.get("strategy_name", "canonical_v2")

    # run_canonical_strategy'e uygun parametreleri geçir
    ticker_file = config.get("ticker_file", "data/tickers_nasdaq100.txt")
    period = config.get("period", "5y")
    output_dir = output_base_dir / "runs" / f"exp_{experiment_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    runner = experiment_runner or run_canonical_strategy
    try:
        summary_record = runner(
            ticker_file=ticker_file,
            period=period,
            output_dir=output_dir,
            strategy_mode=config.get("strategy_mode", "breakout_volume_momentum_exit"),
            exit_mode=config.get("exit_mode", "n_day_low_exit"),
            breakout_lookback=int(config.get("breakout_lookback", 10)),
            volume_spike_multiplier=float(config.get("volume_spike_multiplier", 1.5)),
            holding_days=int(config.get("holding_days", 20)),
            stop_loss=float(config.get("stop_loss", 0.06)),
            exit_lookback=int(config.get("exit_lookback", 20)),
            max_positions=int(config.get("max_positions", 5)),
            position_sizing=config.get("sizing_mode", config.get("position_sizing", "equal_weight")),
            ranking_mode=config.get("ranking_mode", "combined_score"),
            market_regime_filter=config.get("market_regime_filter", "qqq_above_sma200"),
            relative_strength_filter=config.get("relative_strength_filter", "rs_6m_positive"),
            trend_quality_filter=config.get("trend_quality_filter", "none"),
        )
    except Exception as e:  # pylint: disable=broad-except
        logger.warning("Deney %s hata: %s", experiment_id, e)
        summary_record = {}
    metrics = _extract_metrics_from_summary(summary_record) if summary_record else {k: None for k in METRIC_COLUMNS}

    param_json = json.dumps({k: v for k, v in config.items() if k not in ("ticker_file", "strategy_name")}, default=str)
    row = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "strategy_name": strategy_name,
        "parameter_json": param_json,
        **{k: config.get(k) for k in ["breakout_lookback", "volume_spike_multiplier", "holding_days", "stop_loss", "max_positions", "sizing_mode"] if k in config},
        **metrics,
    }
    return row


def run_parameter_sweep(
    param_grid: Dict[str, List[Any]],
    base_config: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    experiment_runner: Optional[Any] = None,
) -> pd.DataFrame:
    """
    Parametre grid'inin tüm kombinasyonları için deney çalıştırır;
    sonuçları parameter_sweep_results.csv olarak yazar.
    """
    output_dir = Path(output_dir or DEFAULT_RESEARCH_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_config = base_config or {}
    grid_list = generate_parameter_grid(param_grid)
    rows: List[Dict[str, Any]] = []
    for i, params in enumerate(grid_list):
        config = _merge_config(base_config, params)
        logger.info("Parameter sweep %d/%d: %s", i + 1, len(grid_list), params)
        row = run_single_experiment(config, output_base_dir=output_dir, experiment_runner=experiment_runner)
        rows.append(row)
    df = pd.DataFrame(rows)
    out_path = output_dir / "parameter_sweep_results.csv"
    df.to_csv(out_path, index=False)
    logger.info("Parameter sweep tamamlandı: %s (%d satır)", out_path, len(df))
    try:
        register_experiment(
            PIPELINE_MODE_PARAMETER_SWEEP,
            research_results_dir=output_dir,
            parameters={"param_grid_size": len(grid_list), "base_config": base_config},
        )
    except Exception:  # pylint: disable=broad-except
        pass
    return df


def run_walk_forward_test(
    ticker_file: str | Path = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    training_window_years: int = 3,
    test_window_years: int = 1,
    step_years: int = 1,
    output_dir: Optional[Path] = None,
    breakout_lookbacks: Optional[List[int]] = None,
    volume_spike_multipliers: Optional[List[float]] = None,
    max_positions: int = 5,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Walk-forward doğrulama çalıştırır; mevcut run_walk_forward_validation kullanır.
    Her fold: train penceresinde en iyi parametreler seçilir, test penceresinde OOS metrikleri alınır.
    Sonuçlar walk_forward_results.csv olarak yazar.
    """
    output_dir = Path(output_dir or DEFAULT_RESEARCH_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_df, _train_grid_df, _oos_trades_df, _aggregate = run_walk_forward_validation(
        ticker_file=ticker_file,
        period=period,
        train_years=training_window_years,
        test_years=test_window_years,
        step_years=step_years,
        breakout_lookbacks=breakout_lookbacks or [10, 15, 20],
        volume_spike_multipliers=volume_spike_multipliers or [1.2, 1.5, 2.0],
        max_positions=max_positions,
        **kwargs,
    )
    if summary_df.empty:
        summary_df = pd.DataFrame(columns=[
            "train_start", "train_end", "test_start", "test_end",
            "best_parameters", "test_total_trades", "test_win_rate", "test_cumulative_return", "test_max_drawdown",
        ])
    else:
        best_params = summary_df.apply(
            lambda r: json.dumps({
                "selected_breakout_lookback": r.get("selected_breakout_lookback"),
                "selected_volume_spike_multiplier": r.get("selected_volume_spike_multiplier"),
            }, default=str),
            axis=1,
        )
        summary_df = summary_df.copy()
        summary_df["best_parameters"] = best_params
    out_path = output_dir / "walk_forward_results.csv"
    summary_df.to_csv(out_path, index=False)
    logger.info("Walk-forward tamamlandı: %s (%d fold)", out_path, len(summary_df))
    try:
        register_experiment(
            PIPELINE_MODE_WALK_FORWARD,
            research_results_dir=output_dir,
            date_range={"start": None, "end": None},
            parameters={"training_window_years": training_window_years, "test_window_years": test_window_years},
        )
    except Exception:  # pylint: disable=broad-except
        pass
    return summary_df


def run_strategy_comparison(
    strategies: List[Dict[str, Any]],
    output_dir: Optional[Path] = None,
    experiment_runner: Optional[Any] = None,
) -> pd.DataFrame:
    """
    Birden fazla strateji konfigürasyonunu aynı koşullarda çalıştırır;
    sonuçları strategy_comparison_results.csv olarak yazar.
    strategies: her biri strategy_name, (ticker_file), period ve strateji parametreleri içeren dict listesi.
    """
    output_dir = Path(output_dir or DEFAULT_RESEARCH_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for cfg in strategies:
        cfg = dict(cfg)
        if "strategy_name" not in cfg:
            cfg["strategy_name"] = "unnamed"
        row = run_single_experiment(cfg, output_base_dir=output_dir, experiment_runner=experiment_runner)
        rows.append(row)
    df = pd.DataFrame(rows)
    out_path = output_dir / "strategy_comparison_results.csv"
    df.to_csv(out_path, index=False)
    logger.info("Strateji karşılaştırması tamamlandı: %s (%d strateji)", out_path, len(df))
    try:
        register_experiment(
            PIPELINE_MODE_STRATEGY_COMPARISON,
            research_results_dir=output_dir,
            strategy_set_name="comparison",
        )
    except Exception:  # pylint: disable=broad-except
        pass
    return df
