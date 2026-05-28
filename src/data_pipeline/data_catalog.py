# -*- coding: utf-8 -*-
"""
Veri kataloğu: canonical yollar, evren isimleri ve benchmark listesi.

Tüm pipeline bileşenleri veri konumunu bu modül üzerinden alır.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

# Proje kökü: bu dosyanın src/data_pipeline/ içinde olduğu varsayılır
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Tek canonical market data kök dizini
DATA_ROOT = _PROJECT_ROOT / "data" / "market_data"

# Benchmark'ların tutulduğu evren adı
BENCHMARK_UNIVERSE = "benchmarks"

# Varsayılan benchmark sembolleri (SPY, QQQ)
DEFAULT_BENCHMARK_TICKERS: List[str] = ["SPY", "QQQ"]


def get_market_data_dir(universe: str) -> Path:
    """
    Evren adına göre market data klasörünü döndürür.
    Örnek: nasdaq100 -> data/market_data/nasdaq100
    """
    path = DATA_ROOT / universe.strip().lower()
    return path


def get_ticker_path(universe: str, ticker: str) -> Path:
    """
    Evren + ticker için canonical CSV dosya yolunu döndürür.
    Örnek: nasdaq100, AAPL -> data/market_data/nasdaq100/AAPL.csv
    """
    directory = get_market_data_dir(universe)
    safe_ticker = ticker.strip().upper()
    return directory / f"{safe_ticker}.csv"


def get_benchmark_path(ticker: str) -> Path:
    """
    Benchmark ticker için canonical CSV yolunu döndürür.
    Örnek: SPY -> data/market_data/benchmarks/SPY.csv
    """
    return get_ticker_path(BENCHMARK_UNIVERSE, ticker)


def ensure_universe_dir(universe: str) -> Path:
    """Evren klasörünü oluşturur (yoksa) ve döndürür."""
    path = get_market_data_dir(universe)
    path.mkdir(parents=True, exist_ok=True)
    return path
