from __future__ import annotations

"""
Basit evren (universe) sağlamlık testi koşucusu.

Aynı strateji konfigürasyonlarını farklı ticker evrenleri (sektör bazlı listeler)
üzerinde çalıştırıp, walk-forward validation sonuçlarını karşılaştırmak için
experiment_runner modülünü ince bir sargı (wrapper) ile kullanır.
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


DEFAULT_UNIVERSE_FILES: list[str] = [
    "data/tickers_tech.txt",
    "data/tickers_semiconductors.txt",
    "data/tickers_finance.txt",
    "data/tickers_healthcare.txt",
    "data/tickers_consumer.txt",
    "data/tickers_etf.txt",
]


PRIMARY_CANDIDATE = {
    "strategy_mode": "breakout_volume_trend",
    "holding_days": 5,
    "stop_loss": 0.05,
}

SECONDARY_CANDIDATE = {
    "strategy_mode": "breakout_and_volume",
    "holding_days": 7,
    "stop_loss": 0.05,
}


def _universe_name_from_path(path: str) -> str:
    """
    Dosya yolundan evren adını türetir.
    Örn. data/tickers_tech.txt -> tech
    """
    stem = Path(path).stem
    if stem.startswith("tickers_"):
        return stem.replace("tickers_", "", 1)
    return stem


def _summaries_to_universe_dataframe(
    rows: List[dict],
) -> pd.DataFrame:
    """
    Universe tabanlı deney satırlarını DataFrame'e dönüştürür.
    """
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame.from_records(rows)


def _print_universe_robustness_summary(df: pd.DataFrame) -> None:
    """
    Universe bazında validation_excess_vs_spy ortalamalarını özetler.
    """
    if df.empty or "universe_name" not in df.columns or "validation_excess_vs_spy" not in df.columns:
        print("Universe sağlamlık özeti: uygun veri bulunamadı.")
        return

    clean = df.dropna(subset=["validation_excess_vs_spy"])
    if clean.empty:
        print("Universe sağlamlık özeti: validation_excess_vs_spy sütunu boş.")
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

    print("\nUniverse robustness summary (validation_excess_vs_spy ortalaması):\n")
    print("Tüm universeler:")
    print(grouped.to_string(index=False))
    print("")

    print("Top universes (en yüksek validation_excess_vs_spy):")
    print(top.to_string(index=False))
    print("")

    print("Weak universes (en düşük validation_excess_vs_spy):")
    print(bottom.to_string(index=False))
    print("")


def parse_args() -> argparse.Namespace:
    """
    Universe deney koşucu için basit CLI argümanları.
    Varsayılan olarak 2y period ve sabit evren dosyaları kullanılır.
    """
    parser = argparse.ArgumentParser(
        description="Farklı ticker evrenleri (sektör bazlı listeler) üzerinde aynı strateji konfigürasyonlarını çalıştır.",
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
        default="outputs/experiments/universe_experiments_summary.csv",
        help="Universe bazlı deney özetlerinin yazılacağı CSV dosyası.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Universe sağlamlık deneylerini çalıştırır.
    """
    setup_logging()
    args = parse_args()

    rows: List[dict] = []

    candidates = [PRIMARY_CANDIDATE, SECONDARY_CANDIDATE]

    for ticker_file in args.ticker_files:
        universe_name = _universe_name_from_path(ticker_file)
        for candidate in candidates:
            strategy_mode = candidate["strategy_mode"]
            h_days = candidate["holding_days"]
            s_loss = candidate["stop_loss"]

            exp_name = f"universe_{universe_name}_{args.period}_{strategy_mode}_h{h_days}_s{str(s_loss).replace('.', 'p')}"

            logger.info(
                "Universe deney çalışıyor: universe=%s, file=%s, period=%s, mode=%s, holding_days=%s, stop_loss=%s",
                universe_name,
                ticker_file,
                args.period,
                strategy_mode,
                h_days,
                s_loss,
            )

            summary: ExperimentSummary = run_single_experiment(
                experiment_name=exp_name,
                ticker_file=ticker_file,
                period=args.period,
                strategy_mode=strategy_mode,
                walk_forward=True,
                holding_days=h_days,
                stop_loss=s_loss,
            )

            row = asdict(summary)
            # Universe ve grid bilgilerini açık kolonlara da yazalım.
            row.update(
                {
                    "universe_name": universe_name,
                    "ticker_file": ticker_file,
                    "holding_days": summary.holding_days,
                    "stop_loss": summary.stop_loss,
                    "strategy_mode": summary.strategy_mode,
                }
            )
            rows.append(row)

    df = _summaries_to_universe_dataframe(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Universe deney özeti CSV olarak kaydedildi: %s", output_path)

    # Terminale kısa bir universe sağlamlık özeti yazalım.
    _print_universe_robustness_summary(df)


if __name__ == "__main__":
    main()

