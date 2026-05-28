# -*- coding: utf-8 -*-
"""
Market data downloader soyutlaması.

Dış kaynaktan OHLCV verisi çeker. Store katmanından bağımsızdır;
ileride yfinance yerine başka provider eklenebilir.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Optional

import pandas as pd

from .market_data_store import normalize_ohlcv_dataframe

logger = logging.getLogger(__name__)


class MarketDataDownloader(ABC):
    """
    Piyasa verisi indirme arayüzü.
    Tarih aralığı veya period ile veri çekilir.
    """

    @abstractmethod
    def download(
        self,
        ticker: str,
        *,
        start_date: Optional[date | str] = None,
        end_date: Optional[date | str] = None,
        period: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Tek ticker için OHLCV indirir.
        start_date/end_date veya period verilmeli.
        Başarısızsa None, başarılıysa canonical formata yakın DataFrame döner.
        """
        ...


class YFinanceMarketDataDownloader(MarketDataDownloader):
    """
    yfinance tabanlı indirici.
    Mevcut data_fetcher kullanılır; provider değişimine tek noktadan uyum sağlar.
    """

    def __init__(self, delay_between_requests: float = 0.4):
        self.delay_between_requests = delay_between_requests

    def download(
        self,
        ticker: str,
        *,
        start_date: Optional[date | str] = None,
        end_date: Optional[date | str] = None,
        period: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        if not period and not (start_date and end_date):
            logger.warning("Ticker %s: period veya start_date/end_date gerekli.", ticker)
            return None

        # yfinance period kullanımı tercih edilir (örn. "5d", "1mo", "1y")
        if period:
            yf_period = period
        else:
            yf_period = self._date_range_to_period(start_date, end_date)

        from ..data_fetcher import fetch_single_ticker

        result = fetch_single_ticker(ticker, period=yf_period, auto_adjust=True)
        if result.data is None or result.data.empty:
            if result.error:
                logger.warning("Ticker %s indirilemedi: %s", ticker, result.error)
            return None

        df = result.data
        # yfinance tek ticker'da index Date, kolonlar Open, High, Low, Close, Volume (Adj Close opsiyonel)
        out = normalize_ohlcv_dataframe(df)
        if out.empty:
            logger.warning("Ticker %s normalize sonrası boş.", ticker)
            return None
        return out

    @staticmethod
    def _date_range_to_period(
        start_date: Optional[date | str],
        end_date: Optional[date | str],
    ) -> str:
        """Tarih aralığını yfinance period benzeri tahmine çevirir (max 1y)."""
        if not start_date or not end_date:
            return "1y"
        try:
            if isinstance(start_date, str):
                start_date = datetime.strptime(start_date[:10], "%Y-%m-%d").date()
            if isinstance(end_date, str):
                end_date = datetime.strptime(end_date[:10], "%Y-%m-%d").date()
            delta = (end_date - start_date).days
            if delta <= 7:
                return "5d"
            if delta <= 60:
                return "1mo"
            if delta <= 365:
                return "1y"
            return "2y"
        except Exception:  # pylint: disable=broad-except
            return "1y"
