from __future__ import annotations

"""
Veri indirme işlemlerini yöneten modül.
yfinance üzerinden tekli ve çoklu hisse verisi çekmek için kullanılır.

Not: Yahoo Finance API bazen rate limit veya geçici hata nedeniyle None/boş yanıt
döner; yfinance bunu işlerken TypeError("'NoneType' object is not subscriptable")
logluyor. Bu loglar yfinance kaynaklıdır; bizim kod FetchResult(data=None) ile
devam eder.
"""

import logging
import time
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Ardışık istekler arası gecikme (saniye); rate limit ve None hatalarını azaltır
FETCH_DELAY_SECONDS = 0.4


@dataclass
class FetchResult:
    """Tek bir sembol için veri indirme sonucunu temsil eder."""

    ticker: str
    data: Optional[pd.DataFrame]
    error: Optional[str] = None


def fetch_single_ticker(
    ticker: str,
    period: str,
    auto_adjust: bool = True,
) -> FetchResult:
    """
    Tek bir sembol için tarihsel günlük OHLCV verisi indirir.
    Hata veya boş veri durumunda error alanı doldurulur.
    """
    try:
        logger.info("Veri indiriliyor: %s (period=%s)", ticker, period)
        df = yf.download(
            tickers=ticker,
            period=period,
            interval="1d",
            auto_adjust=auto_adjust,
            progress=False,
        )

        if df is None:
            msg = "Boş veri döndü veya veri indirilemedi (geçersiz sembol ya da veri yok)."
            logger.warning("Ticker %s için veri boş/indirilemedi: %s", ticker, msg)
            return FetchResult(ticker=ticker, data=None, error=msg)
        if not isinstance(df, pd.DataFrame):
            msg = "Beklenmeyen veri türü (yfinance hatası)."
            logger.warning("Ticker %s için veri geçersiz: %s", ticker, msg)
            return FetchResult(ticker=ticker, data=None, error=msg)
        if df.empty:
            msg = "Boş veri döndü veya veri indirilemedi (geçersiz sembol ya da veri yok)."
            logger.warning("Ticker %s için veri boş/indirilemedi: %s", ticker, msg)
            return FetchResult(ticker=ticker, data=None, error=msg)

        # Bazı yfinance sürümlerinde tek ticker bile çok seviyeli kolonla dönebilir.
        # Bu durumda ilk seviye isimlerini kullanarak kolonları düzleştiriyoruz.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]

        # Kolon adlarını sadeleştirmek için yeniden isimlendirme yapılabilir.
        rename_map = {}
        if "Adj Close" in df.columns:
            rename_map["Adj Close"] = "AdjClose"
        if rename_map:
            df = df.rename(columns=rename_map)

        # Tarih indeksinin temiz olduğundan emin olmak için sıralama yapılır.
        df = df.sort_index()

        return FetchResult(ticker=ticker, data=df)
    except Exception as exc:  # pylint: disable=broad-except
        msg = f"Veri indirme sırasında hata oluştu: {exc}"
        logger.exception("Ticker %s için hata: %s", ticker, msg)
        return FetchResult(ticker=ticker, data=None, error=msg)


def fetch_multiple_tickers(
    tickers: list[str],
    period: str,
    auto_adjust: bool = True,
    delay_between_requests: float = FETCH_DELAY_SECONDS,
) -> Dict[str, FetchResult]:
    """
    Birden fazla sembol için veri indirir ve her biri için FetchResult döndürür.
    Başarısız olan semboller de sonuç sözlüğünde error alanı dolu şekilde bulunur.
    delay_between_requests: İstekler arası bekleme (saniye); Yahoo rate limit ve
    'NoneType' hatalarını azaltmak için kullanılır.
    """
    results: Dict[str, FetchResult] = {}
    for i, ticker in enumerate(tickers):
        if i > 0 and delay_between_requests > 0:
            time.sleep(delay_between_requests)
        result = fetch_single_ticker(ticker=ticker, period=period, auto_adjust=auto_adjust)
        results[ticker] = result
    return results

