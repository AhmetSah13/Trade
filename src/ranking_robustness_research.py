from __future__ import annotations

# -*- coding: utf-8 -*-
"""
Ranking Robustness Research.

Amaç: breakout_volume_momentum_exit + n_day_low_exit (holding_days=20, exit_lookback=20)
konfigürasyonunda portföy sonuçlarının gerçekten ranking katmanından mı geldiğini
test etmek; baseline ve breakout_strength ile random ranking kontrolünü karşılaştırmak.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config.settings import EXIT_SETTINGS
from .backtest import run_portfolio_backtest
from .main import compute_spy_benchmark_return
from .portfolio_simulation_runner import (
    _average_concurrent_positions_and_utilization,
    _load_and_enrich_data,
)
from .utils import setup_logging


logger = logging.getLogger(__name__)


def _run_deterministic_ranking(
    data_by_ticker: Dict[str, pd.DataFrame],
    ticker_file: str | Path,
    period: str,
    strategy_mode: str,
    stop_loss: float,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    holding_days: int,
    exit_mode: str,
    exit_lookback: int,
    max_positions_list: List[int],
    ranking_modes: List[str],
    spy_return: float,
) -> List[Dict[str, object]]:
    """baseline ve breakout_strength ranking modları için tek seferlik portföy backtest sonuçları."""
    rows: List[Dict[str, object]] = []
    base_artifacts_dir = Path("outputs") / "ranking_robustness_logs"
    base_artifacts_dir.mkdir(parents=True, exist_ok=True)

    for rank_mode in ranking_modes:
        rmode = (rank_mode or "baseline").strip().lower()
        for max_pos in max_positions_list:
            curve_label = f"det_{rmode}_n{max_pos}"
            trade_log_file = base_artifacts_dir / f"{curve_label}_log.csv"
            validation_path = trade_log_file.with_name("portfolio_validation.csv")

            summary = run_portfolio_backtest(
                data_by_ticker=data_by_ticker,
                holding_days=holding_days,
                stop_loss=stop_loss,
                max_positions=max_pos,
                strategy_mode=strategy_mode,
                trade_log_path=trade_log_file,
                volume_spike_multiplier=volume_spike_multiplier,
                ranking_mode=rmode,
                exit_mode=exit_mode,
                atr_period=EXIT_SETTINGS.atr_period,
                atr_multiplier=EXIT_SETTINGS.atr_multiplier,
                exit_lookback=exit_lookback,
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

            rows.append(
                {
                    "strategy_name": f"{strategy_mode}_h{holding_days}_{exit_mode}",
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
    return rows


def _run_random_ranking(
    data_by_ticker: Dict[str, pd.DataFrame],
    ticker_file: str | Path,
    period: str,
    strategy_mode: str,
    stop_loss: float,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    holding_days: int,
    exit_mode: str,
    exit_lookback: int,
    max_positions_list: List[int],
    spy_return: float,
    random_runs: int,
    base_seed: int,
) -> (List[Dict[str, object]], List[Dict[str, object]]):
    """
    ranking_mode='random' ile N kez portföy backtest çalıştırır; hem her run'ı hem de
    max_positions bazında özet istatistikleri döndürür.
    """
    per_run_rows: List[Dict[str, object]] = []
    aggregated_rows: List[Dict[str, object]] = []
    base_artifacts_dir = Path("outputs") / "ranking_robustness_logs"
    base_artifacts_dir.mkdir(parents=True, exist_ok=True)

    for max_pos in max_positions_list:
        cum_list: List[float] = []
        ex_list: List[float] = []
        dd_list: List[float] = []
        avg_hold_list: List[float] = []
        avg_conc_list: List[float] = []
        util_list: List[float] = []
        skipped_list: List[float] = []

        for run_idx in range(random_runs):
            seed = base_seed + run_idx + max_pos * 1000
            rng = np.random.default_rng(seed)
            curve_label = f"rand_n{max_pos}_run{run_idx}"
            trade_log_file = base_artifacts_dir / f"{curve_label}_log.csv"
            validation_path = trade_log_file.with_name("portfolio_validation.csv")

            summary = run_portfolio_backtest(
                data_by_ticker=data_by_ticker,
                holding_days=holding_days,
                stop_loss=stop_loss,
                max_positions=max_pos,
                strategy_mode=strategy_mode,
                trade_log_path=trade_log_file,
                volume_spike_multiplier=volume_spike_multiplier,
                ranking_mode="random",
                exit_mode=exit_mode,
                atr_period=EXIT_SETTINGS.atr_period,
                atr_multiplier=EXIT_SETTINGS.atr_multiplier,
                exit_lookback=exit_lookback,
                take_profit_pct=None,
                rng=rng,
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

            per_run_rows.append(
                {
                    "strategy_name": f"{strategy_mode}_h{holding_days}_{exit_mode}",
                    "ticker_file": str(ticker_file),
                    "period": period,
                    "exit_mode": exit_mode,
                    "holding_days": holding_days,
                    "max_positions": max_pos,
                    "ranking_mode": "random",
                    "run_index": run_idx,
                    "seed": seed,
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

            cum_list.append(summary.cumulative_return)
            ex_list.append(excess)
            dd_list.append(summary.max_drawdown)
            avg_hold_list.append(avg_holding_days)
            avg_conc_list.append(avg_concurrent)
            util_list.append(utilization)
            skipped_list.append(skipped)

        # Dağılım istatistikleri
        cum_arr = np.array(cum_list, dtype=float)
        ex_arr = np.array(ex_list, dtype=float)
        dd_arr = np.array(dd_list, dtype=float)

        row = {
            "strategy_name": f"{strategy_mode}_h{holding_days}_{exit_mode}",
            "ticker_file": str(ticker_file),
            "period": period,
            "exit_mode": exit_mode,
            "holding_days": holding_days,
            "max_positions": max_pos,
            "ranking_mode": "random",
            "random_runs": random_runs,
            "random_mean_cumulative_return": float(cum_arr.mean()),
            "random_median_cumulative_return": float(np.median(cum_arr)),
            "random_std_cumulative_return": float(cum_arr.std(ddof=0)),
            "random_mean_excess_vs_spy": float(ex_arr.mean()),
            "random_median_excess_vs_spy": float(np.median(ex_arr)),
            "random_p05_excess_vs_spy": float(np.percentile(ex_arr, 5)),
            "random_p95_excess_vs_spy": float(np.percentile(ex_arr, 95)),
            "random_mean_max_drawdown": float(dd_arr.mean()),
            "random_median_max_drawdown": float(np.median(dd_arr)),
            "average_holding_duration_days": float(np.nanmean(avg_hold_list)),
            "average_concurrent_positions": float(np.nanmean(avg_conc_list)),
            "utilization_ratio": float(np.nanmean(util_list)),
            "skipped_trades_due_to_full_capacity": float(np.nanmean(skipped_list)),
        }
        aggregated_rows.append(row)

    return aggregated_rows, per_run_rows


def run_ranking_robustness_research(
    ticker_file: str | Path,
    period: str,
    strategy_mode: str,
    stop_loss: float,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    exit_mode: str,
    holding_days: int,
    exit_lookback: int,
    max_positions_list: List[int],
    random_runs: int,
    random_seed: int,
    output_path: str | Path,
    random_runs_output_path: str | Path | None = None,
) -> None:
    ticker_file = Path(ticker_file)
    output_path = Path(output_path)
    if random_runs_output_path is not None:
        random_runs_output_path = Path(random_runs_output_path)

    data_with_indicators = _load_and_enrich_data(
        ticker_file=ticker_file,
        period=period,
        breakout_lookback=breakout_lookback,
        strategy_mode=strategy_mode,
    )
    if not data_with_indicators:
        logger.warning("Veri yüklenemedi veya boş.")
        return

    spy_return = compute_spy_benchmark_return(period)
    if spy_return is None:
        spy_return = float("nan")

    det_rows = _run_deterministic_ranking(
        data_by_ticker=data_with_indicators,
        ticker_file=ticker_file,
        period=period,
        strategy_mode=strategy_mode,
        stop_loss=stop_loss,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
        holding_days=holding_days,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
        max_positions_list=max_positions_list,
        ranking_modes=["baseline", "breakout_strength"],
        spy_return=spy_return,
    )

    rand_agg_rows, rand_run_rows = _run_random_ranking(
        data_by_ticker=data_with_indicators,
        ticker_file=ticker_file,
        period=period,
        strategy_mode=strategy_mode,
        stop_loss=stop_loss,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
        holding_days=holding_days,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
        max_positions_list=max_positions_list,
        spy_return=spy_return,
        random_runs=random_runs,
        base_seed=random_seed,
    )

    # Ana karşılaştırma CSV: deterministic + random aggregated
    main_rows: List[Dict[str, object]] = []
    main_rows.extend(det_rows)
    main_rows.extend(rand_agg_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(main_rows).to_csv(output_path, index=False)
    logger.info("Ranking robustness karşılaştırma CSV yazıldı: %s", output_path)

    # random per-run detay CSV (isteğe bağlı)
    if random_runs_output_path is not None:
        random_runs_output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rand_run_rows).to_csv(random_runs_output_path, index=False)
        logger.info("Ranking random run detayları yazıldı: %s", random_runs_output_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ranking robustness çalışması: baseline / breakout_strength / random ranking karşılaştırması."
    )
    parser.add_argument("--ticker-file", type=str, required=True)
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--strategy-mode", type=str, default="breakout_volume_momentum_exit")
    parser.add_argument("--stop-loss", type=float, default=0.06)
    parser.add_argument("--breakout-lookback", type=int, default=20)
    parser.add_argument("--volume-spike-multiplier", type=float, default=1.5)
    parser.add_argument("--exit-mode", type=str, default="n_day_low_exit")
    parser.add_argument("--holding-days", type=int, default=20)
    parser.add_argument("--exit-lookback", type=int, default=20)
    parser.add_argument("--max-positions", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/ranking_robustness_comparison.csv",
        help="Ana karşılaştırma CSV yolu",
    )
    parser.add_argument(
        "--random-runs-output",
        type=str,
        default="outputs/ranking_robustness_random_runs.csv",
        help="Random run detay CSV yolu",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    run_ranking_robustness_research(
        ticker_file=args.ticker_file,
        period=args.period,
        strategy_mode=args.strategy_mode,
        stop_loss=args.stop_loss,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        exit_mode=args.exit_mode,
        holding_days=args.holding_days,
        exit_lookback=args.exit_lookback,
        max_positions_list=args.max_positions,
        random_runs=args.random_runs,
        random_seed=args.random_seed,
        output_path=args.output,
        random_runs_output_path=args.random_runs_output,
    )


if __name__ == "__main__":
    main()

