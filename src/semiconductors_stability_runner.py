from __future__ import annotations

"""
Yarı iletkenler (semiconductors) evreni için odaklı stabilite testi koşucusu.

Amaç:
- Universe = semiconductors için,
- strategy_mode = breakout_and_volume sabitken,
- yakın parametre setleri (holding_days ve stop_loss) ve birden fazla period (1y, 2y, 3y)
  üzerinde walk-forward validation sonuçlarını karşılaştırmak.

Bu modül, mevcut experiment_runner + backtest + walk-forward altyapısını kullanır;
herhangi bir ek model veya canlı işlem mantığı içermez.
"""

from dataclasses import asdict
from pathlib import Path
from typing import List

import argparse
import logging

import pandas as pd

from .experiment_runner import ExperimentSummary, run_single_experiment
from .utils import setup_logging


logger = logging.getLogger(__name__)


DEFAULT_TICKER_FILE = "data/tickers_semiconductors.txt"
DEFAULT_PERIODS = ["1y", "2y", "3y"]
DEFAULT_HOLDING_DAYS = [5, 7, 10]
DEFAULT_STOP_LOSS_LIST = [0.04, 0.05, 0.06]
STRATEGY_MODE = "breakout_and_volume"


def _rows_to_dataframe(rows: List[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame.from_records(rows)


def _compute_stability_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basit bir "stabil" tanımı uygular:
    - validation_excess_vs_spy > 0
    - validation_total_trades >= 10
    bu koşulların sağlandığı period sayısı >= 2 olan (strategy_mode, holding_days, stop_loss)
    kombinasyonlarını "stable" olarak işaretler.
    """
    required_cols = {"period", "strategy_mode", "holding_days", "stop_loss",
                     "validation_excess_vs_spy", "validation_total_trades"}
    if df.empty or not required_cols.issubset(df.columns):
        return pd.DataFrame()

    clean = df.dropna(subset=["validation_excess_vs_spy", "validation_total_trades"])
    if clean.empty:
        return pd.DataFrame()

    passed = clean[
        (clean["validation_excess_vs_spy"] > 0)
        & (clean["validation_total_trades"].fillna(0) >= 10)
    ]
    if passed.empty:
        return pd.DataFrame()

    grouped = (
        passed.groupby(["strategy_mode", "holding_days", "stop_loss"])
        .agg(
            periods_passed=("period", "nunique"),
        )
        .reset_index()
    )
    grouped["is_stable"] = grouped["periods_passed"] >= 2
    return grouped.sort_values(by=["is_stable", "periods_passed"], ascending=[False, False])


def _print_stability_summary(df: pd.DataFrame) -> None:
    """
    Terminale kısa bir stabilite özeti yazar:
    A) validation_excess_vs_spy'ye göre en iyi adaylar
    B) validation_cumulative_return'a göre en iyi adaylar
    C) Basit "stability" yorumu
    """
    if df.empty:
        print("Semiconductors stability: uygun veri yok.")
        return

    print("\nSemiconductors stability grid – breakout_and_volume modu\n")

    # A) En iyi adaylar (validation_excess_vs_spy)
    if "validation_excess_vs_spy" in df.columns:
        best_excess = (
            df.dropna(subset=["validation_excess_vs_spy"])
            .sort_values(by="validation_excess_vs_spy", ascending=False)
            .head(10)
        )
        cols = [
            c
            for c in [
                "period",
                "strategy_mode",
                "holding_days",
                "stop_loss",
                "validation_excess_vs_spy",
                "validation_cumulative_return",
                "validation_total_trades",
                "max_drawdown",
            ]
            if c in best_excess.columns
        ]
        print("A) En iyi adaylar (validation_excess_vs_spy'ye göre):")
        print(best_excess[cols].to_string(index=False))
        print("")

    # B) En iyi adaylar (validation_cumulative_return)
    if "validation_cumulative_return" in df.columns:
        best_val = (
            df.dropna(subset=["validation_cumulative_return"])
            .sort_values(by="validation_cumulative_return", ascending=False)
            .head(10)
        )
        cols = [
            c
            for c in [
                "period",
                "strategy_mode",
                "holding_days",
                "stop_loss",
                "validation_cumulative_return",
                "validation_excess_vs_spy",
                "validation_total_trades",
                "max_drawdown",
            ]
            if c in best_val.columns
        ]
        print("B) En iyi adaylar (validation_cumulative_return'a göre):")
        print(best_val[cols].to_string(index=False))
        print("")

    # C) Basit stabilite yorumu
    stable_df = _compute_stability_flags(df)
    print("C) Stabilite yorumu (validation_excess_vs_spy > 0 ve validation_total_trades >= 10):\n")
    if stable_df.empty:
        print("Hiçbir konfigürasyon en az 2 farklı periodda bu koşulları sağlayamadı (tümü 'fragile').\n")
    else:
        print("Aşağıdaki konfigürasyonlar, en az 2 farklı periodda pozitif validation_excess_vs_spy\n"
              "ve yeterli trade sayısı ile 'daha istikrarlı' görünüyor:\n")
        print(stable_df.to_string(index=False))
        print("")


def parse_args() -> argparse.Namespace:
    """
    Semiconductors stability koşucu için CLI argümanları.
    Varsayılan olarak:
    - universe: data/tickers_semiconductors.txt
    - periodler: 1y, 2y, 3y
    - strategy_mode: breakout_and_volume
    - holding_days: 5, 7, 10
    - stop_loss: 0.04, 0.05, 0.06
    """
    parser = argparse.ArgumentParser(
        description="Semiconductors evreni için breakout_and_volume stratejisinin yakın parametrelerde ve çoklu periodlarda stabilitesini test et.",
    )
    parser.add_argument(
        "--ticker-file",
        type=str,
        default=DEFAULT_TICKER_FILE,
        help="Semiconductors universe ticker dosyası (varsayılan: data/tickers_semiconductors.txt).",
    )
    parser.add_argument(
        "--periods",
        type=str,
        nargs="+",
        default=DEFAULT_PERIODS,
        help="Test edilecek periodler (varsayılan: 1y 2y 3y).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/experiments/semiconductors_stability_summary.csv",
        help="Stabilite grid özetinin yazılacağı CSV dosyası.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Semiconductors evreni için odaklı stabilite ızgarasını çalıştırır.
    """
    setup_logging()
    args = parse_args()

    rows: List[dict] = []

    for period in args.periods:
        for h_days in DEFAULT_HOLDING_DAYS:
            for s_loss in DEFAULT_STOP_LOSS_LIST:
                exp_name = (
                    f"semi_stab_{period}_{STRATEGY_MODE}"
                    f"_h{h_days}_s{str(s_loss).replace('.', 'p')}"
                )
                logger.info(
                    "Semiconductors stability deney: period=%s, mode=%s, holding_days=%s, stop_loss=%s",
                    period,
                    STRATEGY_MODE,
                    h_days,
                    s_loss,
                )
                summary: ExperimentSummary = run_single_experiment(
                    experiment_name=exp_name,
                    ticker_file=args.ticker_file,
                    period=period,
                    strategy_mode=STRATEGY_MODE,
                    walk_forward=True,
                    holding_days=h_days,
                    stop_loss=s_loss,
                )

                row = asdict(summary)
                # Parametreleri ve universe adını açıkça ekleyelim.
                row.update(
                    {
                        "universe_name": "semiconductors",
                        "ticker_file": args.ticker_file,
                        "strategy_mode": summary.strategy_mode,
                        "holding_days": summary.holding_days,
                        "stop_loss": summary.stop_loss,
                    }
                )
                rows.append(row)

    df = _rows_to_dataframe(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Semiconductors stability özeti CSV olarak kaydedildi: %s", output_path)

    _print_stability_summary(df)


if __name__ == "__main__":
    main()

