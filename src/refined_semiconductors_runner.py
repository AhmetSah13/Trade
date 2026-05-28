from __future__ import annotations

"""
Refined semiconductors runner.

Amaç:
- Semiconductors için önerilen konfigürasyonu (breakout_and_volume, holding_days=10, stop_loss=0.05)
  hem geniş semiconductors evreninde hem de alt evrenlerde (fabless, equipment, memory, foundry)
  ve birden fazla periodda (2y, 3y) çalıştırıp walk-forward validation sonuçlarını karşılaştırmak.

Bu modül, mevcut experiment_runner + backtest + walk-forward altyapısını kullanır;
herhangi bir ML, canlı işlem veya optimizasyon mantığı eklemez.
"""

from dataclasses import asdict
from pathlib import Path
from typing import List

import argparse
import logging

import pandas as pd

from .experiment_runner import ExperimentSummary, run_single_experiment
from .utils import setup_logging
from .universe_experiment_runner import _universe_name_from_path
from config.recommended_configs import RECOMMENDED_SEMICONDUCTORS_CONFIG


logger = logging.getLogger(__name__)


DEFAULT_TICKER_FILES: list[str] = [
    "data/tickers_semiconductors.txt",
    "data/tickers_semis_fabless.txt",
    "data/tickers_semis_equipment.txt",
    "data/tickers_semis_memory.txt",
    "data/tickers_semis_foundry.txt",
]

DEFAULT_PERIODS: list[str] = ["2y", "3y"]


def _rows_to_dataframe(rows: List[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame.from_records(rows)


def _print_refined_semis_summary(df: pd.DataFrame) -> None:
    """
    Terminale kısa bir refined semiconductors özeti yazar:
    - Universe bazında ortalama validation_excess_vs_spy
    - Universe bazında ortalama validation_total_trades (varsa)
    - En iyi ve en zayıf alt evrenler
    """
    if df.empty or "universe_name" not in df.columns:
        print("Refined semiconductors özeti: uygun veri bulunamadı.")
        return

    if "validation_excess_vs_spy" not in df.columns:
        print("validation_excess_vs_spy kolonu yok; performans özeti verilemiyor.")
        return

    clean = df.dropna(subset=["validation_excess_vs_spy"])
    if clean.empty:
        print("validation_excess_vs_spy sütunu boş; performans özeti verilemiyor.")
        return

    agg_dict = {"validation_excess_vs_spy": "mean"}
    has_val_trades = "validation_total_trades" in clean.columns
    if has_val_trades:
        agg_dict["validation_total_trades"] = "mean"

    grouped = (
        clean.groupby("universe_name", as_index=False)
        .agg(agg_dict)
        .rename(
            columns={
                "validation_excess_vs_spy": "avg_validation_excess_vs_spy",
                "validation_total_trades": "avg_validation_total_trades",
            }
        )
    )

    grouped = grouped.sort_values(by="avg_validation_excess_vs_spy", ascending=False)
    top = grouped.head(3)
    bottom = grouped.tail(3)

    print("\nRefined semiconductors summary (validation_excess_vs_spy odaklı):\n")
    print("Universe başına ortalama validation_excess_vs_spy"
          + (" ve validation_total_trades:" if has_val_trades else ":"))
    print(grouped.to_string(index=False))
    print("")

    print("Best sub-universes (en yüksek avg_validation_excess_vs_spy):")
    print(top.to_string(index=False))
    print("")

    print("Weak sub-universes (en düşük avg_validation_excess_vs_spy):")
    print(bottom.to_string(index=False))
    print("")


def parse_args() -> argparse.Namespace:
    """
    Refined semiconductors koşucu için CLI argümanları.
    Varsayılan:
    - ticker dosyaları: geniş semis + fabless/equipment/memory/foundry
    - periodler: 2y, 3y
    - konfig: RECOMMENDED_SEMICONDUCTORS_CONFIG
    """
    parser = argparse.ArgumentParser(
        description="Refined semiconductors evrenleri üzerinde önerilen semiconductors konfigürasyonunu çalıştır.",
    )
    parser.add_argument(
        "--ticker-files",
        type=str,
        nargs="+",
        default=DEFAULT_TICKER_FILES,
        help="Bir veya daha fazla semiconductors/alt-evren ticker dosyası (varsayılan: geniş + alt evrenler).",
    )
    parser.add_argument(
        "--periods",
        type=str,
        nargs="+",
        default=DEFAULT_PERIODS,
        help="Test edilecek periodler (varsayılan: 2y 3y).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/experiments/refined_semiconductors_summary.csv",
        help="Refined semiconductors özetinin yazılacağı CSV dosyası.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Önerilen semiconductors konfigürasyonunu, geniş ve alt semis evrenlerinde
    ve birden fazla periodda çalıştırır.
    """
    setup_logging()
    args = parse_args()

    cfg = RECOMMENDED_SEMICONDUCTORS_CONFIG
    strategy_mode = cfg["strategy_mode"]
    h_days = cfg["holding_days"]
    s_loss = cfg["stop_loss"]

    rows: List[dict] = []

    for ticker_file in args.ticker_files:
        universe_name = _universe_name_from_path(ticker_file)
        for period in args.periods:
            exp_name = (
                f"refined_semis_{universe_name}_{period}_{strategy_mode}"
                f"_h{h_days}_s{str(s_loss).replace('.', 'p')}"
            )

            logger.info(
                "Refined semiconductors deney: universe=%s, file=%s, period=%s, mode=%s, holding_days=%s, stop_loss=%s",
                universe_name,
                ticker_file,
                period,
                strategy_mode,
                h_days,
                s_loss,
            )

            summary: ExperimentSummary = run_single_experiment(
                experiment_name=exp_name,
                ticker_file=ticker_file,
                period=period,
                strategy_mode=strategy_mode,
                walk_forward=True,
                holding_days=h_days,
                stop_loss=s_loss,
            )

            row = asdict(summary)
            row.update(
                {
                    "universe_name": universe_name,
                    "ticker_file": ticker_file,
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
    logger.info("Refined semiconductors özeti CSV olarak kaydedildi: %s", output_path)

    _print_refined_semis_summary(df)


if __name__ == "__main__":
    main()

