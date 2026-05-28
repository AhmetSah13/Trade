# -*- coding: utf-8 -*-
"""
Data pipeline modülü.

Piyasa verisini indirme, saklama ve günlük güncelleme için tek tip altyapı.
Research, backtest ve paper trading aynı canonical store'u kullanır.
"""

from .data_catalog import (
    DATA_ROOT,
    BENCHMARK_UNIVERSE,
    DEFAULT_BENCHMARK_TICKERS,
    get_market_data_dir,
    get_ticker_path,
    get_benchmark_path,
)

# Not: market_data_store pandas'a bağlıdır. Ortamda pandas yoksa,
# data_pipeline paketinin tamamını import etmek yerine, pandas-bağımlı
# fonksiyonları opsiyonel olarak expose ederiz.
try:
    from .market_data_store import (  # type: ignore
        CANONICAL_COLUMNS,
        normalize_ohlcv_dataframe,
        read_ticker_csv,
        write_ticker_csv,
        merge_and_persist,
        load_ticker_from_store,
        load_universe_from_store,
        period_to_date_range,
        load_benchmark_tickers_from_store,
        load_benchmarks_from_store,
    )
except ImportError:
    CANONICAL_COLUMNS = None  # type: ignore[assignment]
    normalize_ohlcv_dataframe = None  # type: ignore[assignment]
    read_ticker_csv = None  # type: ignore[assignment]
    write_ticker_csv = None  # type: ignore[assignment]
    merge_and_persist = None  # type: ignore[assignment]
    load_ticker_from_store = None  # type: ignore[assignment]
    load_universe_from_store = None  # type: ignore[assignment]
    period_to_date_range = None  # type: ignore[assignment]
    load_benchmark_tickers_from_store = None  # type: ignore[assignment]
    load_benchmarks_from_store = None  # type: ignore[assignment]
try:
    from .market_data_downloader import MarketDataDownloader, YFinanceMarketDataDownloader  # type: ignore
except ImportError:
    MarketDataDownloader = None  # type: ignore[assignment]
    YFinanceMarketDataDownloader = None  # type: ignore[assignment]

try:
    from .daily_data_updater import run_daily_update  # type: ignore
except ImportError:
    run_daily_update = None  # type: ignore[assignment]

__all__ = [
    "DATA_ROOT",
    "BENCHMARK_UNIVERSE",
    "DEFAULT_BENCHMARK_TICKERS",
    "get_market_data_dir",
    "get_ticker_path",
    "get_benchmark_path",
    "CANONICAL_COLUMNS",
    "normalize_ohlcv_dataframe",
    "read_ticker_csv",
    "write_ticker_csv",
    "merge_and_persist",
    "load_ticker_from_store",
    "load_universe_from_store",
    "period_to_date_range",
    "load_benchmark_tickers_from_store",
    "load_benchmarks_from_store",
    "MarketDataDownloader",
    "YFinanceMarketDataDownloader",
    "run_daily_update",
]
