from __future__ import annotations

"""
Tek bir hissenin indikatörlerine göre sinyal üretiminden sorumlu modül.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import logging
import pandas as pd

from config.settings import DATA_SETTINGS
from .scoring import score_signals
from .signals import compute_raw_signals_from_row


logger = logging.getLogger(__name__)


@dataclass
class TickerScanResult:
    """Tek bir sembol için tarama sonucunu temsil eder."""

    ticker: str
    last_date: pd.Timestamp
    last_close: float
    sma20: float | None
    sma50: float | None
    rsi14: float | None
    avg_volume20: float | None
    signals: Dict[str, bool]
    score: int
    data_status: str  # "ok", "insufficient_data", "download_failed"


def evaluate_signals_for_dataframe(
    ticker: str,
    df: pd.DataFrame,
    volume_spike_multiplier: Optional[float] = None,
    breakout_lookback: Optional[int] = None,
) -> TickerScanResult:
    """
    Verilen DataFrame'in son satırına bakarak sinyalleri değerlendirir.
    Gerekli indikatör kolonlarının (`SMA20`, `SMA50`, `RSI14`, `PrevHigh20`, `PrevAvgVolume20`) hazır olduğu varsayılır.
    Yeterli veri yoksa data_status uygun şekilde işaretlenir.
    """
    if df.empty:
        logger.warning("Ticker %s için veri boş, sinyal hesaplanamayacak.", ticker)
        return TickerScanResult(
            ticker=ticker,
            last_date=pd.NaT,
            last_close=float("nan"),
            sma20=None,
            sma50=None,
            rsi14=None,
            avg_volume20=None,
            signals={"breakout": False, "volume_spike": False, "rsi_oversold": False, "trend_confirmation": False},
            score=0,
            data_status="download_failed",
        )

    # Yeterli geçmiş veri yoksa sinyal değerlendirmek sağlıksız olacağı için durum işaretlenir.
    lookback = (
        breakout_lookback
        if breakout_lookback is not None
        else DATA_SETTINGS.breakout_lookback
    )
    min_required_days = max(
        DATA_SETTINGS.sma_short_window,
        DATA_SETTINGS.sma_long_window,
        DATA_SETTINGS.rsi_period,
        lookback,
        DATA_SETTINGS.volume_avg_window,
    )
    last_row = df.iloc[-1]

    if len(df) < min_required_days:
        logger.warning(
            "Ticker %s için yeterli tarihsel veri yok (gün sayısı=%d, gereken=%d).",
            ticker,
            len(df),
            min_required_days,
        )
        last_close = float(last_row["Close"])
        return TickerScanResult(
            ticker=ticker,
            last_date=df.index[-1],
            last_close=last_close,
            sma20=None,
            sma50=None,
            rsi14=None,
            avg_volume20=None,
            signals={"breakout": False, "volume_spike": False, "rsi_oversold": False, "trend_confirmation": False},
            score=0,
            data_status="insufficient_data",
        )

    last_close = float(last_row["Close"])
    sma20 = float(last_row["SMA20"]) if pd.notna(last_row.get("SMA20")) else None
    sma50 = float(last_row["SMA50"]) if pd.notna(last_row.get("SMA50")) else None
    rsi14 = float(last_row["RSI14"]) if pd.notna(last_row.get("RSI14")) else None
    avg_volume20 = (
        float(last_row["PrevAvgVolume20"]) if pd.notna(last_row.get("PrevAvgVolume20")) else None
    )

    signals: Dict[str, bool] = compute_raw_signals_from_row(
        last_row, volume_spike_multiplier=volume_spike_multiplier
    )
    score = score_signals(signals)

    return TickerScanResult(
        ticker=ticker,
        last_date=df.index[-1],
        last_close=last_close,
        sma20=sma20,
        sma50=sma50,
        rsi14=rsi14,
        avg_volume20=avg_volume20,
        signals=signals,
        score=score,
        data_status="ok",
    )

