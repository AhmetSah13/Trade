# -*- coding: utf-8 -*-
"""
Günlük veri güncelleyici.

Mevcut CSV'leri okur, son tarihi bulur, sadece eksik günleri indirir ve merge eder.
Bir ticker hata verse bile pipeline çökmez; log ve özet rapor üretilir.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .data_catalog import (
    BENCHMARK_UNIVERSE,
    DEFAULT_BENCHMARK_TICKERS,
    ensure_universe_dir,
    get_benchmark_path,
    get_ticker_path,
)
from .market_data_downloader import MarketDataDownloader, YFinanceMarketDataDownloader
from .market_data_store import read_ticker_csv, merge_and_persist

logger = logging.getLogger(__name__)

# Güncelleme için indirilecek aralık (eksik günleri yakalamak için yeterli)
UPDATE_FETCH_PERIOD = "1mo"
# Dosya yokken ilk doldurma için kullanılan period
INITIAL_FETCH_PERIOD = "2y"


@dataclass
class UpdateResult:
    """Tek ticker güncelleme sonucu."""
    ticker: str
    success: bool
    rows_added: int = 0
    error: Optional[str] = None
    path: Optional[Path] = None


@dataclass
class DailyUpdateReport:
    """Tüm güncelleme çalıştırmasının özeti."""
    updated: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    total_rows_added: int = 0
    results: List[UpdateResult] = field(default_factory=list)

    def to_log_summary(self) -> str:
        lines = [
            "--- Günlük güncelleme özeti ---",
            f"Güncellenen: {len(self.updated)} ticker",
            f"Başarısız: {len(self.failed)} ticker",
            f"Toplam eklenen satır: {self.total_rows_added}",
        ]
        if self.updated:
            lines.append("Güncellenen: " + ", ".join(self.updated))
        if self.failed:
            lines.append("Başarısız: " + ", ".join(self.failed))
        return "\n".join(lines)


def _last_trading_date(df: pd.DataFrame) -> Optional[pd.Timestamp]:
    """DataFrame'deki son tarihi döndürür (Date kolonu sıralı kabul edilir)."""
    if df is None or df.empty or "Date" not in df.columns:
        return None
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    if df.empty:
        return None
    return df["Date"].max()


def _update_single_ticker(
    ticker: str,
    universe: str,
    downloader: MarketDataDownloader,
    report: DailyUpdateReport,
    initial_period: str = INITIAL_FETCH_PERIOD,
) -> None:
    """
    Tek ticker için: mevcut dosyayı oku, son tarihi bul, eksik günleri indir, merge et.
    Dosya yoksa initial_period ile ilk indirme yapılır.
    Hata durumunda ticker report.failed'a eklenir; pipeline devam eder.
    """
    path = get_ticker_path(universe, ticker)
    existing = read_ticker_csv(path)

    last_date = _last_trading_date(existing)
    # Dosya yoksa veya boşsa daha uzun period ile ilk doldurma
    fetch_period = UPDATE_FETCH_PERIOD if last_date is not None else initial_period
    new_df = downloader.download(ticker, period=fetch_period)
    if new_df is None or new_df.empty:
        report.failed.append(ticker)
        report.results.append(UpdateResult(ticker=ticker, success=False, error="Veri indirilemedi veya boş döndü"))
        logger.warning("Ticker güncellenemedi (veri yok): %s", ticker)
        return

    # Sadece mevcut veride olmayan tarihleri al (son tarihten sonrakiler)
    new_df["Date"] = pd.to_datetime(new_df["Date"], errors="coerce")
    new_df = new_df.dropna(subset=["Date"])
    if last_date is not None:
        new_df = new_df[new_df["Date"] > last_date]
    if new_df.empty:
        report.updated.append(ticker)
        report.results.append(UpdateResult(ticker=ticker, success=True, rows_added=0, path=path))
        logger.info("Ticker zaten güncel: %s", ticker)
        return

    try:
        rows_added = merge_and_persist(existing, new_df, path)
        report.updated.append(ticker)
        report.total_rows_added += rows_added
        report.results.append(UpdateResult(ticker=ticker, success=True, rows_added=rows_added, path=path))
        logger.info("Ticker güncellendi: %s, eklenen satır: %d, dosya: %s", ticker, rows_added, path)
    except Exception as exc:  # pylint: disable=broad-except
        report.failed.append(ticker)
        report.results.append(UpdateResult(ticker=ticker, success=False, error=str(exc)))
        logger.exception("Ticker güncellenirken hata: %s - %s", ticker, exc)


def run_daily_update(
    ticker_file: Optional[Path] = None,
    universe: str = "nasdaq100",
    tickers: Optional[List[str]] = None,
    update_benchmarks: bool = True,
    downloader: Optional[MarketDataDownloader] = None,
    delay_between_requests: float = 0.4,
    initial_period: str = INITIAL_FETCH_PERIOD,
) -> DailyUpdateReport:
    """
    Günlük güncelleme akışını çalıştırır.
    ticker_file veya tickers verilmeli. update_benchmarks True ise SPY/QQQ da güncellenir.
    """
    report = DailyUpdateReport()
    downloader = downloader or YFinanceMarketDataDownloader(delay_between_requests=delay_between_requests)

    # Ticker listesi
    all_tickers: List[str] = []
    if tickers:
        all_tickers.extend(tickers)
    if ticker_file and Path(ticker_file).exists():
        from ..utils import read_tickers_file
        file_tickers = read_tickers_file(Path(ticker_file))
        all_tickers.extend(file_tickers)
    all_tickers = list(dict.fromkeys([t.strip().upper() for t in all_tickers if t]))

    if not all_tickers and not update_benchmarks:
        logger.warning("Güncellenecek ticker yok.")
        return report

    ensure_universe_dir(universe)
    for i, ticker in enumerate(all_tickers):
        if i > 0:
            time.sleep(delay_between_requests)
        _update_single_ticker(ticker, universe, downloader, report, initial_period=initial_period)

    if update_benchmarks:
        ensure_universe_dir(BENCHMARK_UNIVERSE)
        for ticker in DEFAULT_BENCHMARK_TICKERS:
            time.sleep(delay_between_requests)
            path = get_benchmark_path(ticker)
            existing = read_ticker_csv(path)  # her benchmark için mevcut dosyayı oku
            last_date = _last_trading_date(existing)
            fetch_period = UPDATE_FETCH_PERIOD if last_date is not None else initial_period
            new_df = downloader.download(ticker, period=fetch_period)
            if new_df is None or new_df.empty:
                report.failed.append(ticker)
                report.results.append(UpdateResult(ticker=ticker, success=False, error="Benchmark verisi indirilemedi"))
                continue
            new_df["Date"] = pd.to_datetime(new_df["Date"], errors="coerce")
            new_df = new_df.dropna(subset=["Date"])
            if last_date is not None:
                new_df = new_df[new_df["Date"] > last_date]
            if new_df.empty:
                report.updated.append(ticker)
                continue
            try:
                rows_added = merge_and_persist(existing, new_df, path)
                report.updated.append(ticker)
                report.total_rows_added += rows_added
                logger.info("Benchmark güncellendi: %s, eklenen: %d", ticker, rows_added)
            except Exception as exc:  # pylint: disable=broad-except
                report.failed.append(ticker)
                report.results.append(UpdateResult(ticker=ticker, success=False, error=str(exc)))

    logger.info("%s", report.to_log_summary())
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Market data günlük güncelleyici: CSV'leri okur, eksik günleri indirir ve birleştirir.",
    )
    parser.add_argument(
        "--ticker-file",
        type=str,
        default=None,
        help="Ticker listesi dosyası (örn. data/tickers_nasdaq100.txt)",
    )
    parser.add_argument(
        "--universe",
        type=str,
        default="nasdaq100",
        help="Evren adı (data/market_data/<universe>/ altına yazılır)",
    )
    parser.add_argument(
        "--no-benchmarks",
        action="store_true",
        help="SPY/QQQ benchmark güncellemesini atla",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.4,
        help="İstekler arası gecikme (saniye)",
    )
    parser.add_argument(
        "--initial-period",
        type=str,
        default=INITIAL_FETCH_PERIOD,
        help="Dosya yokken ilk indirmede kullanılacak period (örn. 2y, 5y)",
    )
    return parser.parse_args()


def main() -> None:
    from ..utils import setup_logging
    setup_logging()
    args = parse_args()
    if not args.ticker_file and args.universe == "nasdaq100":
        # Varsayılan: proje data/tickers_nasdaq100.txt
        root = Path(__file__).resolve().parent.parent.parent
        default_file = root / "data" / "tickers_nasdaq100.txt"
        if default_file.exists():
            args.ticker_file = str(default_file)
    if not args.ticker_file:
        logger.warning("--ticker-file verilmedi; yalnızca benchmark güncellenecek (--no-benchmarks kullanmadıysanız).")
    report = run_daily_update(
        ticker_file=Path(args.ticker_file) if args.ticker_file else None,
        universe=args.universe,
        update_benchmarks=not args.no_benchmarks,
        delay_between_requests=args.delay,
        initial_period=args.initial_period,
    )
    if report.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
