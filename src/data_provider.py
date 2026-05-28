"""
Veri sağlayıcı soyutlaması.

Tüm piyasa verisi erişimi bu arayüz üzerinden yapılır; böylece ileride
cache veya feature store tabanlı sağlayıcılar eklenebilir.
data_fetcher modülü kaldırılmaz, mevcut yfinance mantığı bu katmanın arkasında kalır.
"""

from __future__ import annotations

from typing import Dict, Protocol

from .data_fetcher import FetchResult, fetch_multiple_tickers


class DataProvider(Protocol):
    """
    Piyasa verisi sağlayıcı arayüzü.

    get_data: verilen ticker listesi ve period için her ticker'a ait FetchResult döndürür.
    """

    def get_data(
        self,
        tickers: list[str],
        period: str,
        auto_adjust: bool = True,
    ) -> Dict[str, FetchResult]:
        ...


class YFinanceDataProvider:
    """
    yfinance tabanlı veri sağlayıcısı.
    Mevcut data_fetcher.fetch_multiple_tickers kullanır; varsayılan sağlayıcıdır.
    """

    def get_data(
        self,
        tickers: list[str],
        period: str,
        auto_adjust: bool = True,
    ) -> Dict[str, FetchResult]:
        return fetch_multiple_tickers(
            tickers=tickers,
            period=period,
            auto_adjust=auto_adjust,
        )
