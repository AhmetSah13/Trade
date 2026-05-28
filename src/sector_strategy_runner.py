from __future__ import annotations

"""
Sektör-spesifik strateji koşucusu.

Bu modül, universe/sektör adına göre önceden seçilmiş strateji ayarlarını
(`sector_strategy_config`) kullanarak, mevcut backtest ve walk-forward
altyapısı üzerinde basit bir “sektör-strateji çerçevesi” uygular.

Amaç, canlı işlem değil; farklı sektör evrenlerinde hangi kural setinin
daha umut verici davrandığını görmek için ince bir araştırma katmanı sağlamaktır.
"""

from dataclasses import asdict
from pathlib import Path
from typing import List

import argparse
import logging

import pandas as pd

from .experiment_runner import ExperimentSummary, run_single_experiment
from .sector_strategy_config import get_strategy_for_universe
from .universe_experiment_runner import _universe_name_from_path
from .utils import setup_logging


logger = logging.getLogger(__name__)


DEFAULT_UNIVERSE_FILES: list[str] = [
    "data/tickers_tech.txt",
    "data/tickers_semiconductors.txt",
    "data/tickers_finance.txt",
    "data/tickers_healthcare.txt",
    "data/tickers_consumer.txt",
    "data/tickers_etf.txt",
]


def _rows_to_dataframe(rows: List[dict]) -> pd.DataFrame:
    """Sektör-strateji özet satırlarını DataFrame'e dönüştürür."""
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame.from_records(rows)


def _print_sector_strategy_summary(df: pd.DataFrame) -> None:
    """
    Universe/sektör bazında validation_excess_vs_spy ortalamasını
    ve seçilen strateji modunu özetler.
    """
    if df.empty or "universe_name" not in df.columns:
        print("Sector strategy özeti: uygun veri bulunamadı.")
        return

    # Hangi universe için hangi strateji seçilmiş?
    print("\nSector-specific strategy configs (seçilen mod ve parametreler):\n")
    cols_cfg = [c for c in ["universe_name", "strategy_mode", "holding_days", "stop_loss"] if c in df.columns]
    if cols_cfg:
        unique_cfg = df[cols_cfg].drop_duplicates().sort_values(by="universe_name")
        print(unique_cfg.to_string(index=False))
        print("")

    if "validation_excess_vs_spy" not in df.columns:
        print("validation_excess_vs_spy kolonu yok; performans özeti verilemiyor.")
        return

    clean = df.dropna(subset=["validation_excess_vs_spy"])
    if clean.empty:
        print("validation_excess_vs_spy sütunu boş; performans özeti verilemiyor.")
        return

    grouped = (
        clean.groupby("universe_name")["validation_excess_vs_spy"]
        .mean()
        .reset_index()
        .rename(columns={"validation_excess_vs_spy": "avg_validation_excess_vs_spy"})
    )
    grouped = grouped.sort_values(by="avg_validation_excess_vs_spy", ascending=False)

    top = grouped.head(3)
    bottom = grouped.tail(3)

    print("Sector strategy validation özeti (avg_validation_excess_vs_spy):\n")
    print("Tüm universeler:")
    print(grouped.to_string(index=False))
    print("")

    print("Best universes (sector-specific strateji ile):")
    print(top.to_string(index=False))
    print("")

    print("Weak universes (sector-specific strateji ile):")
    print(bottom.to_string(index=False))
    print("")


def parse_args() -> argparse.Namespace:
    """
    Sektör-strateji koşucu için basit CLI argümanları.
    Varsayılan olarak 2y period ve sabit evren dosyaları kullanılır.
    """
    parser = argparse.ArgumentParser(
        description="Universe/sektör adına göre seçilmiş strateji konfigürasyonlarını çalıştır.",
    )
    parser.add_argument(
        "--ticker-files",
        type=str,
        nargs="+",
        default=DEFAULT_UNIVERSE_FILES,
        help="Bir veya daha fazla ticker dosyası yolu (varsayılan: sektör bazlı örnek dosyalar).",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="2y",
        help="yfinance period parametresi (varsayılan: 2y).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/experiments/sector_strategy_summary.csv",
        help="Sektör-strateji özetlerinin yazılacağı CSV dosyası.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Sektör-spesifik strateji konfigürasyonlarını, verilen universelerde
    walk-forward backtest ile çalıştırır.
    """
    setup_logging()
    args = parse_args()

    rows: List[dict] = []

    for ticker_file in args.ticker_files:
        universe_name = _universe_name_from_path(ticker_file)
        cfg = get_strategy_for_universe(universe_name)

        logger.info(
            "Sector strategy deney çalışıyor: universe=%s, file=%s, period=%s, mode=%s, holding_days=%s, stop_loss=%s",
            universe_name,
            ticker_file,
            args.period,
            cfg.strategy_mode,
            cfg.holding_days,
            cfg.stop_loss,
        )

        exp_name = (
            f"sector_{universe_name}_{args.period}_{cfg.strategy_mode}"
            f"_h{cfg.holding_days}_s{str(cfg.stop_loss).replace('.', 'p')}"
        )

        summary: ExperimentSummary = run_single_experiment(
            experiment_name=exp_name,
            ticker_file=ticker_file,
            period=args.period,
            strategy_mode=cfg.strategy_mode,
            walk_forward=True,
            holding_days=cfg.holding_days,
            stop_loss=cfg.stop_loss,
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
    logger.info("Sektör-strateji özeti CSV olarak kaydedildi: %s", output_path)

    _print_sector_strategy_summary(df)


if __name__ == "__main__":
    main()

