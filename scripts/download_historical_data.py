"""
Geçmiş veri indirme script'i.

Amaç:
- `data/tickers_nasdaq100.txt` içindeki tüm tickers için yfinance ile
  2015-01-01'den bugüne otomatik ayarlı (auto_adjust=True) OHLCV verisi indir.
- Veriyi mevcut canonical store formatına normalize edip:
    data/market_data/nasdaq100/{TICKER}.csv
  şeklinde kaydet.
- Benchmark olarak QQQ ve SPY için aynı aralıkta:
    data/market_data/benchmarks/QQQ.csv
    data/market_data/benchmarks/SPY.csv
  dosyalarını güncelle.
- Hata veren tickers'ı atla ve logla; sonunda özet yaz.
"""

from __future__ import annotations

import logging
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf

# Repo kökünü Python import yoluna ekle (örn. `python scripts/<...>.py` için).
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data_pipeline.data_catalog import (
    ensure_universe_dir,
    get_benchmark_path,
    get_ticker_path,
)
from src.data_pipeline.market_data_store import write_ticker_csv
from src.utils import read_tickers_file


logger = logging.getLogger(__name__)


TICKER_FILE_NASDAQ100 = Path("data/tickers_nasdaq100.txt")
BENCHMARK_TICKERS = ["QQQ", "SPY"]

START_DATE = "2015-01-01"
DELAY_BETWEEN_REQUESTS_SEC = 0.2


def _yfinance_download(
    ticker: str,
    start: str,
    end: str,
) -> Optional[pd.DataFrame]:
    """
    yfinance ile tek ticker için OHLCV indirir.
    Başarılı dönerse canonical normalizasyona uygun DataFrame döndürür.
    """
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return None

    # yfinance'da index genelde Date olur; Date'yi kesinleştir.
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index, errors="coerce")
        except Exception:  # noqa: BLE001
            return None
    df = df.copy()
    df.index.name = "Date"

    # Sadece canonical OHLCV kolonlarını seçelim.
    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        logger.warning("Ticker %s: eksik kolonlar: %s", ticker, missing)
        return None

    out = df[needed].copy()
    # yfinance tek ticker'da bile MultiIndex sütun döndürebiliyor: ('Open','AAPL') gibi.
    # Canonical store için düz kolon adlarına çevirelim.
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]
    # MultiIndex düzleştirmeden sonra hedef kolonlar dışarıda kaldıysa tekrar kontrol edelim.
    # (eksik kolon olursa bu fonksiyon None döndürür)
    missing2 = [c for c in needed if c not in out.columns]
    if missing2:
        logger.warning("Ticker %s: normalize sonrası eksik kolonlar: %s", ticker, missing2)
        return None
    return out


def _date_range_from_df(df: pd.DataFrame) -> Tuple[str, str, int]:
    dmin = df.index.min()
    dmax = df.index.max()
    if hasattr(dmin, "date"):
        dmin_str = str(dmin.date())
    else:
        dmin_str = str(dmin)
    if hasattr(dmax, "date"):
        dmax_str = str(dmax.date())
    else:
        dmax_str = str(dmax)
    return dmin_str, dmax_str, int(len(df))


def _load_ticker_list() -> List[str]:
    if not TICKER_FILE_NASDAQ100.exists():
        raise FileNotFoundError(f"Ticker dosyası bulunamadı: {TICKER_FILE_NASDAQ100}")
    tickers = read_tickers_file(TICKER_FILE_NASDAQ100)
    if not tickers:
        raise ValueError(f"Ticker listesi boş: {TICKER_FILE_NASDAQ100}")
    return [t.strip().upper() for t in tickers]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    tickers = _load_ticker_list()

    # yfinance için end değeri genellikle hariç (exclusive); bir gün ekleyelim.
    today = date.today()
    end_date = (today.replace(day=1) if today.year < 1900 else today)
    end_str = (datetime.combine(end_date, datetime.min.time()).date()).isoformat()
    # Exclusive olsun diye +1 gün:
    end_str = (pd.Timestamp(today) + pd.Timedelta(days=1)).date().isoformat()

    ensure_universe_dir("nasdaq100")
    ensure_universe_dir("benchmarks")

    başarılı = 0
    başarısız = 0

    for i, ticker in enumerate(tickers, start=1):
        try:
            logger.info("[%d/%d] İndiriliyor: %s", i, len(tickers), ticker)
            df = _yfinance_download(
                ticker=ticker,
                start=START_DATE,
                end=end_str,
            )
            if df is None or df.empty:
                raise RuntimeError("yfinance boş veri döndürdü")

            start_s, end_s, n_rows = _date_range_from_df(df)
            logger.info(
                "Kaydediliyor: %s | satır=%d | aralık=%s → %s",
                ticker,
                n_rows,
                start_s,
                end_s,
            )

            out_path = get_ticker_path("nasdaq100", ticker)
            write_ticker_csv(df, out_path)
            başarılı += 1

        except Exception as exc:  # noqa: BLE001
            başarısız += 1
            logger.error("Ticker %s indirilemedi/işlenemedi: %s", ticker, exc)
            continue

        if DELAY_BETWEEN_REQUESTS_SEC > 0:
            import time

            time.sleep(DELAY_BETWEEN_REQUESTS_SEC)

    # Benchmarklar (QQQ, SPY)
    for i, ticker in enumerate(BENCHMARK_TICKERS, start=1):
        try:
            logger.info("Benchmark [%d/%d] İndiriliyor: %s", i, len(BENCHMARK_TICKERS), ticker)
            df = _yfinance_download(
                ticker=ticker,
                start=START_DATE,
                end=end_str,
            )
            if df is None or df.empty:
                raise RuntimeError("yfinance boş veri döndürdü")

            start_s, end_s, n_rows = _date_range_from_df(df)
            logger.info(
                "Benchmark kaydediliyor: %s | satır=%d | aralık=%s → %s",
                ticker,
                n_rows,
                start_s,
                end_s,
            )

            out_path = get_benchmark_path(ticker)
            write_ticker_csv(df, out_path)
            başarılı += 1

        except Exception as exc:  # noqa: BLE001
            başarısız += 1
            logger.error("Benchmark %s indirilemedi/işlenemedi: %s", ticker, exc)

    logger.info("İşlem bitti. Başarılı=%d, Başarısız=%d", başarılı, başarısız)


if __name__ == "__main__":
    main()

