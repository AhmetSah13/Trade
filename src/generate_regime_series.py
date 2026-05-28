# -*- coding: utf-8 -*-
"""
Market regime serisi üretici.

Benchmark (QQQ) fiyatlarından market_regime_series.csv üretir.
Bullish regime filter deneyi ve günlük sinyal pipeline bu dosyaya bağlıdır.
Çalıştırma: python -m src.generate_regime_series
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .data_pipeline.market_data_store import load_benchmark_tickers_from_store
from .regime_engine import DEFAULT_OUTPUT_PATH, run_regime_engine
from .utils import setup_logging

logger = logging.getLogger(__name__)


def generate_regime_series(
    period: str = "5y",
    benchmark_ticker: str = "QQQ",
    output_path: Path | str | None = None,
) -> Path:
    """
    Benchmark fiyatlarını data store (benchmarks) üzerinden yükler, rejim serisini hesaplar ve CSV yazar.
    Döner: yazılan dosyanın Path'i.
    """
    path = Path(output_path or DEFAULT_OUTPUT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    bench = load_benchmark_tickers_from_store([benchmark_ticker], period=period)
    df = bench.get(benchmark_ticker)
    if df is None or df.empty:
        raise RuntimeError(
            f"Rejim serisi üretilemedi: {benchmark_ticker} verisi store'da yok (period={period})."
        )
    if "Close" not in df.columns:
        raise RuntimeError(
            f"Rejim serisi üretilemedi: {benchmark_ticker} DataFrame'inde Close kolonu yok."
        )

    regime_df = run_regime_engine(df, output_path=path)
    if regime_df.empty:
        raise RuntimeError("Rejim serisi boş döndü; CSV yazılmadı.")
    logger.info("Market regime series yazıldı: %s (satır: %d)", path, len(regime_df))
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark fiyatlarından market_regime_series.csv üretir.",
    )
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--benchmark", type=str, default="QQQ")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Çıktı CSV yolu (varsayılan: outputs/research_results/market_regime_series.csv)",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    output = Path(args.output) if args.output else None
    generate_regime_series(
        period=args.period,
        benchmark_ticker=args.benchmark,
        output_path=output,
    )


if __name__ == "__main__":
    main()
