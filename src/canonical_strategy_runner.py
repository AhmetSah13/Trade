# -*- coding: utf-8 -*-
"""
Canonical Strategy Runner (v2).

Mevcut en iyi strateji adayı (breakout + hacim + momentum + yapısal filtreler)
için tek komutla uçtan uca portföy backtest çalıştırır ve deney çıktıları
(`metadata`, `summary`, `trade_log`, `equity_curve`) üretir.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

# Optional: önceden yüklenmiş veri (research automation önbelleği için)
DataByTicker = Optional[Dict[str, pd.DataFrame]]

from .backtest import Trade, get_all_candidate_trades
from .regime_engine import DEFAULT_OUTPUT_PATH as DEFAULT_REGIME_SERIES_PATH, filter_trades_by_regime
from .main import compute_spy_benchmark_return
from .portfolio_backtest_runner import load_strategy_data
from .portfolio_construction import (
    POSITION_SIZING_EQUAL_WEIGHT,
    PortfolioResult,
    allocate_position_weights,
    compute_portfolio_metrics,
    rank_candidates,
    select_positions_for_day,
    write_outputs,
)
from .structural_filter_research import (
    EXIT_LOOKBACK,
    EXIT_MODE,
    FilterConfig,
    HOLDING_DAYS,
    MAX_POSITIONS,
    POSITION_SIZING,
    RANKING_MODE,
    STOP_LOSS,
    STRATEGY_MODE,
    _build_entry_mask_for_config,
    _build_filter_columns,
    _fetch_benchmarks,
)
from .utils import setup_logging

logger = logging.getLogger(__name__)


def run_canonical_strategy(
    ticker_file: str | Path = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    output_dir: str | Path = "outputs/experiments/canonical_strategy_v2",
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    breakout_lookback: int = 10,
    volume_spike_multiplier: float = 1.2,
    holding_days: int = HOLDING_DAYS,
    stop_loss: float = STOP_LOSS,
    exit_lookback: int = EXIT_LOOKBACK,
    max_positions: int = MAX_POSITIONS,
    position_sizing: str = POSITION_SIZING_EQUAL_WEIGHT,
    ranking_mode: str = RANKING_MODE,
    market_regime_filter: str = "neutral_and_bullish",
    # RS artık varsayılan olarak skorlayıcı; sert filtre devre dışı
    relative_strength_filter: str = "none",
    trend_quality_filter: str = "none",
    data_by_ticker: DataByTicker = None,
) -> Dict[str, Any]:
    """
    Kanonik v2 stratejiyi tam örneklemde çalıştırır ve özet metrikleri döndürür.
    Ayrıca deney klasörüne summary/metadata ve trade_log/equity_curve yazar.
    data_by_ticker verilirse veri tekrar indirilmez (research automation önbelleği).
    """
    ticker_file = str(ticker_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Veri: önbellekten veya indir
    if data_by_ticker is not None and len(data_by_ticker) > 0:
        data = data_by_ticker
    else:
        data = load_strategy_data(
            ticker_file,
            period=period,
            strategy_mode=strategy_mode,
            breakout_lookback=breakout_lookback,
            volume_spike_multiplier=volume_spike_multiplier,
        )
    if not data:
        raise ValueError("Kanonik strateji: veri yüklenemedi.")

    # Yapısal filtre kolonları
    spy_df, qqq_df = _fetch_benchmarks(period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)

    cfg = FilterConfig(
        market_regime=market_regime_filter,
        relative_strength=relative_strength_filter,
        trend_quality=trend_quality_filter,
    )

    # Aday trade'ler
    all_trades = get_all_candidate_trades(
        data_with_filters,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        ranking_mode=ranking_mode,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
    )
    if all_trades and market_regime_filter in ("bullish_only", "neutral_and_bullish"):
        all_trades = filter_trades_by_regime(all_trades, DEFAULT_REGIME_SERIES_PATH, market_regime_filter)
    if not all_trades:
        logger.warning("Kanonik strateji: aday trade yok.")
        result = PortfolioResult()
    else:
        # Filtre maskeleri
        entry_masks: Dict[str, pd.Series] = {}
        for tkr, df in data_with_filters.items():
            entry_masks[tkr] = _build_entry_mask_for_config(df, cfg)

        filtered_trades: list[Trade] = []
        for t in all_trades:
            mask = entry_masks.get(t.ticker)
            if mask is None:
                continue
            allowed = bool(mask.get(t.entry_date, False))
            if allowed:
                filtered_trades.append(t)

        if not filtered_trades:
            logger.warning("Kanonik strateji: filtre sonrası trade yok.")
            result = PortfolioResult()
        else:
            sorted_trades = rank_candidates(filtered_trades, ranking_mode=ranking_mode)
            accepted, slots, n_open_at_entry = select_positions_for_day(sorted_trades, max_positions)
            if not accepted:
                logger.warning("Kanonik strateji: slot kısıtı nedeniyle kabul edilen trade yok.")
                result = PortfolioResult()
            else:
                weights = allocate_position_weights(
                    accepted,
                    slots,
                    n_open_at_entry,
                    position_sizing=position_sizing,
                    max_positions=max_positions,
                    fixed_position_size=None,
                )
                from .portfolio_construction import simulate_portfolio  # type: ignore

                enriched, equity_curve, equity_dates = simulate_portfolio(accepted, weights, slots=slots)
                result = compute_portfolio_metrics(enriched, equity_curve)
                result.equity_dates = equity_dates

    # Özet ve benchmark
    spy_ret = compute_spy_benchmark_return(period)
    spy_val = float(spy_ret) if spy_ret is not None else float("nan")
    excess = result.cumulative_return - spy_val if not pd.isna(spy_val) else float("nan")
    dd_adj = excess - 0.5 * abs(result.max_drawdown) if not pd.isna(excess) else float("nan")

    # Çıktı dosyaları
    write_outputs(
        result,
        output_dir=output_dir,
        trade_log_path=output_dir / "trade_log.csv",
        equity_curve_path=output_dir / "equity_curve.csv",
    )

    experiment_name = output_dir.name
    summary_record: Dict[str, Any] = {
        "experiment_name": experiment_name,
        "canonical_strategy_version": "v2",
        "ticker_file": ticker_file,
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
        "ranking_mode": ranking_mode,
        "market_regime_filter": market_regime_filter,
        "relative_strength_filter": relative_strength_filter,
        "trend_quality_filter": trend_quality_filter,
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
        "dd_adjusted_score": dd_adj,
        "run_directory": str(output_dir),
    }

    # summary.csv / summary.json
    summary_csv = output_dir / "summary.csv"
    summary_json = output_dir / "summary.json"
    pd.DataFrame([summary_record]).to_csv(summary_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary_record, f, ensure_ascii=False, indent=2)

    # metadata.json
    metadata = {
        "experiment_name": experiment_name,
        "canonical_strategy_version": "v2",
        "ticker_file": ticker_file,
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
        "ranking_mode": ranking_mode,
        "market_regime_filter": market_regime_filter,
        "relative_strength_filter": relative_strength_filter,
        "trend_quality_filter": trend_quality_filter,
        "run_directory": str(output_dir),
    }
    meta_path = output_dir / "metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("Kanonik strateji v2 backtest tamamlandı: %s", output_dir)
    return summary_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Canonical strategy v2 runner: yapısal filtreli breakout stratejisini uçtan uca çalıştırır.",
    )
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--output-dir", type=str, default="outputs/experiments/canonical_strategy_v2")
    parser.add_argument("--strategy-mode", type=str, default=STRATEGY_MODE)
    parser.add_argument("--exit-mode", type=str, default=EXIT_MODE)
    parser.add_argument("--breakout-lookback", type=int, default=10)
    parser.add_argument("--volume-spike-multiplier", type=float, default=1.5)
    parser.add_argument("--holding-days", type=int, default=HOLDING_DAYS)
    parser.add_argument("--stop-loss", type=float, default=STOP_LOSS)
    parser.add_argument("--exit-lookback", type=int, default=EXIT_LOOKBACK)
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument(
        "--position-sizing",
        type=str,
        default=POSITION_SIZING_EQUAL_WEIGHT,
        choices=[POSITION_SIZING_EQUAL_WEIGHT, "equal_weight_active", "fixed_fraction"],
    )
    parser.add_argument("--ranking-mode", type=str, default=RANKING_MODE)
    parser.add_argument("--market-regime-filter", type=str, default="qqq_above_sma200")
    parser.add_argument("--relative-strength-filter", type=str, default="rs_6m_positive")
    parser.add_argument("--trend-quality-filter", type=str, default="none")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    run_canonical_strategy(
        ticker_file=args.ticker_file,
        period=args.period,
        output_dir=args.output_dir,
        strategy_mode=args.strategy_mode,
        exit_mode=args.exit_mode,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        exit_lookback=args.exit_lookback,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
        market_regime_filter=args.market_regime_filter,
        relative_strength_filter=args.relative_strength_filter,
        trend_quality_filter=args.trend_quality_filter,
    )


if __name__ == "__main__":
    main()

