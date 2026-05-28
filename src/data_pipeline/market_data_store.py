# -*- coding: utf-8 -*-
"""
Market data store: canonical OHLCV CSV okuma, yazma ve merge.

Veri tek bir yapıda tutulur; duplicate temizlenir, tarih sıralıdır.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from .data_catalog import get_benchmark_path, get_ticker_path

logger = logging.getLogger(__name__)

# Canonical kolon seti (minimum gerekli)
CANONICAL_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]

# yfinance / diğer kaynaklarda kullanılan alternatif isimler
COLUMN_ALIASES = {
    "Adj Close": "AdjClose",
    "AdjClose": "AdjClose",
}


def normalize_ohlcv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    DataFrame'i canonical formata getirir:
    - Tarih kolonu 'Date' (veya index'ten çıkarılır), sıralı
    - Kolonlar: Date, Open, High, Low, Close, Volume (minimum)
    - Duplicate satırlar kaldırılır
    - Eksik kolon varsa loglanır; gerekli kolon yoksa hata değil boş/NaN bırakılabilir
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    out = df.copy()

    # Index DatetimeIndex ise 'Date' kolonuna taşı
    if out.index.name == "Date" or (hasattr(out.index, "name") and out.index.name is not None):
        out = out.reset_index()
    if "Date" not in out.columns and out.index.dtype == "datetime64[ns]":
        out = out.reset_index().rename(columns={"index": "Date"})

    # Kolon isimlerini normalize et
    rename = {}
    for col in out.columns:
        if col in COLUMN_ALIASES:
            rename[col] = COLUMN_ALIASES[col]
    if rename:
        out = out.rename(columns=rename)

    # Eksik canonical kolonları logla (ekleme yapmıyoruz; kaynak sağlamalı)
    for col in CANONICAL_COLUMNS:
        if col not in out.columns:
            logger.warning("Canonical kolon eksik: %s (mevcut: %s)", col, list(out.columns))

    # Sadece canonical kolonları kullan; sıra: Date, Open, High, Low, Close, Volume
    available = [c for c in CANONICAL_COLUMNS if c in out.columns]
    if not available:
        logger.error("Hiçbir canonical kolon bulunamadı; DataFrame boş bırakıldı.")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    order = [c for c in CANONICAL_COLUMNS if c in out.columns]
    out = out[order]

    # Tarih sıralı
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
        out = out.dropna(subset=["Date"])
        out = out.sort_values("Date").reset_index(drop=True)
    out = out.drop_duplicates(subset=["Date"] if "Date" in out.columns else None, keep="last")

    return out


def read_ticker_csv(path: Path) -> pd.DataFrame:
    """
    Canonical formatta kaydedilmiş bir ticker CSV'yi okur.
    Dosya yoksa boş DataFrame (canonical kolonlarla) döner.
    """
    if not path.exists():
        logger.debug("Dosya yok, boş döndürülüyor: %s", path)
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("CSV okuma hatası %s: %s", path, exc)
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    return normalize_ohlcv_dataframe(df)


def write_ticker_csv(df: pd.DataFrame, path: Path) -> None:
    """
    DataFrame'i canonical formatta CSV'ye yazar.
    Klasör yoksa oluşturulur.
    """
    if df is None or df.empty:
        logger.warning("Boş DataFrame yazılıyor: %s", path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_ohlcv_dataframe(df)
    normalized.to_csv(path, index=False, date_format="%Y-%m-%d")
    logger.info("Yazıldı: %s (satır: %d)", path, len(normalized))


def merge_and_persist(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
    path: Path,
) -> int:
    """
    Mevcut veri ile yeni veriyi birleştirir: duplicate tarihler new_df ile güncellenir,
    yeni tarihler eklenir. Sonuç path'e yazılır.
    Döner: eklenen/güncellenen satır sayısı (yaklaşık: birleşim sonrası toplam - önceki toplam).
    """
    if new_df is None or new_df.empty:
        logger.debug("Yeni veri yok, merge atlanıyor: %s", path)
        return 0

    new_norm = normalize_ohlcv_dataframe(new_df)
    if new_norm.empty:
        return 0

    if existing_df is None or existing_df.empty:
        write_ticker_csv(new_norm, path)
        return len(new_norm)

    existing_norm = normalize_ohlcv_dataframe(existing_df)
    if "Date" not in existing_norm.columns or "Date" not in new_norm.columns:
        logger.warning("Date kolonu yok, merge atlanıyor: %s", path)
        return 0

    # Birleştir: new_norm öncelikli (aynı tarihte new kullanılır)
    combined = (
        pd.concat([existing_norm, new_norm], ignore_index=True)
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    prev_len = len(existing_norm)
    write_ticker_csv(combined, path)
    added = len(combined) - prev_len
    return added


def load_ticker_from_store(
    path: Path,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Store'dan tek ticker CSV okuyup isteğe bağlı tarih aralığına filtreler.
    Research/backtest aynı veriyi kullanmak için kullanılır.
    """
    df = read_ticker_csv(path)
    if df.empty:
        return df
    if start_date or end_date:
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        if start_date:
            df = df[df["Date"] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df["Date"] <= pd.to_datetime(end_date)]
    return df.reset_index(drop=True)


def load_universe_from_store(
    universe: str,
    tickers: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> dict:
    """
    Birden fazla ticker için store'dan OHLCV yükler.
    Döner: {ticker: DataFrame}. Eksik/boş dosyalar sözlüğe eklenmez.
    """
    result = {}
    for ticker in tickers:
        path = get_ticker_path(universe, ticker)
        if not path.exists():
            logger.debug("Store'da yok: %s", path)
            continue
        df = load_ticker_from_store(path, start_date=start_date, end_date=end_date)
        if not df.empty:
            result[ticker.strip().upper()] = df
    return result


def period_to_date_range(period: str) -> Tuple[str, str]:
    """
    period string'ini (örn. 5y, 1y, 1mo) yaklaşık (start_date, end_date) ISO string tuple'ına çevirir.
    Tüm store tabanlı yüklemelerde kullanılır.
    """
    now = datetime.now().date()
    period = (period or "1y").strip().lower()
    if period.endswith("y"):
        years = int(period.replace("y", "") or 1)
        start = now - timedelta(days=years * 365)
    elif period.endswith("mo"):
        months = int(period.replace("mo", "") or 1)
        start = now - timedelta(days=months * 30)
    elif period.endswith("d"):
        days = int(period.replace("d", "") or 5)
        start = now - timedelta(days=days)
    else:
        start = now - timedelta(days=365)
    return start.isoformat(), now.isoformat()


def _dataframe_to_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Store'dan okunan DataFrame'de Date kolonunu indekse taşır.
    Mevcut kodlar DatetimeIndex ve Open/High/Low/Close/Volume kolonları bekler.
    """
    if df is None or df.empty:
        return df
    if "Date" in df.columns:
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        df = df.set_index("Date").sort_index()
    return df


def load_benchmark_tickers_from_store(
    tickers: List[str],
    period: str,
) -> dict:
    """
    Benchmark evreninden (data/market_data/benchmarks/) ticker yükler.
    Döner: {ticker: DataFrame} DatetimeIndex, kolonlar Open, High, Low, Close, Volume.
    Eksik dosya olan ticker atlanır.
    """
    start_date, end_date = period_to_date_range(period)
    result = {}
    for ticker in tickers:
        path = get_benchmark_path(ticker.strip().upper())
        if not path.exists():
            logger.debug("Benchmark store'da yok: %s", path)
            continue
        df = load_ticker_from_store(path, start_date=start_date, end_date=end_date)
        if not df.empty:
            result[ticker.strip().upper()] = _dataframe_to_datetime_index(df)
    return result


def load_benchmarks_from_store(period: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    SPY ve QQQ verilerini store'dan yükler.
    Döner: (spy_df, qqq_df); her biri DatetimeIndex, kolonlar Open, High, Low, Close, Volume.
    Dosya yoksa veya boşsa ilgili DataFrame boş pd.DataFrame() döner.
    """
    data = load_benchmark_tickers_from_store(["SPY", "QQQ"], period=period)
    spy_df = data.get("SPY", pd.DataFrame())
    qqq_df = data.get("QQQ", pd.DataFrame())
    if spy_df is None:
        spy_df = pd.DataFrame()
    if qqq_df is None:
        qqq_df = pd.DataFrame()
    return spy_df, qqq_df
