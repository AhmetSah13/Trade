"""
Portfolio Value Reader

paper_equity_tracker.csv'den güncel portföy değerini okur.
Dosya yoksa veya okunamazsa güvenli varsayılan döndürür.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from config.paths import BASELINE_CONFIG, PAPER_EQUITY_TRACKER

logger = logging.getLogger(__name__)

DEFAULT_PORTFOLIO_VALUE = 100_000.0  # Fallback: tracker yoksa


def _load_initial_capital() -> float:
    """
    baseline.yaml'dan gerçek USD başlangıç sermayesini okur.

    Not:
    paper_equity_tracker.csv şu an INITIAL_CAPITAL=1.0 ile normalize üretiliyor.
    Bu yüzden normalize değerleri USD'ye çevirmek için initial_capital ile çarparız.
    """
    try:
        with open(BASELINE_CONFIG, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        pos_cfg = cfg.get("position") or {}
        return float(pos_cfg.get("initial_capital", DEFAULT_PORTFOLIO_VALUE))
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "baseline initial_capital okunamadı: %s — fallback: %.0f",
            exc,
            DEFAULT_PORTFOLIO_VALUE,
        )
        return DEFAULT_PORTFOLIO_VALUE


INITIAL_CAPITAL_USD = _load_initial_capital()


def get_current_portfolio_value(
    tracker_path: Path = PAPER_EQUITY_TRACKER,
    fallback: float = DEFAULT_PORTFOLIO_VALUE,
) -> float:
    """
    paper_equity_tracker.csv'den son portföy değerini okur.
    Dosya yoksa veya hata olursa fallback değerini döndürür.
    """
    if not tracker_path.exists():
        logger.warning(
            "Equity tracker bulunamadı: %s — fallback: %.0f",
            tracker_path,
            fallback,
        )
        return fallback

    try:
        df = pd.read_csv(tracker_path, parse_dates=True)
        if df.empty:
            logger.warning("Equity tracker boş — fallback: %.0f", fallback)
            return fallback

        value_col = _detect_value_column(df)
        if value_col is None:
            logger.warning("Portföy değer kolonu bulunamadı — fallback: %.0f", fallback)
            return fallback

        series = pd.to_numeric(df[value_col], errors="coerce").dropna()
        if series.empty:
            logger.warning("Portföy değer serisi boş (NaN) — fallback: %.0f", fallback)
            return fallback
        first_val = float(series.iloc[0])
        last_val = float(series.iloc[-1])

        # Normalize tespiti:
        # - İlk değer ~1.0 ise (INITIAL_CAPITAL=1.0 normalize) USD'ye çevirmek için çarparız.
        is_normalized = (abs(first_val - 1.0) < 1e-6) or (first_val <= 10.0 and last_val <= 10.0)
        value = last_val * INITIAL_CAPITAL_USD if is_normalized else last_val
        logger.info(
            "Portföy değeri okundu: %.2f (kolon: %s, tracker: %s, normalized=%s)",
            value,
            value_col,
            tracker_path,
            is_normalized,
        )
        return value

    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Equity tracker okuma hatası: %s — fallback: %.0f",
            exc,
            fallback,
        )
        return fallback


def _detect_value_column(df: pd.DataFrame) -> Optional[str]:
    """
    Portföy değerini içeren kolonu otomatik tespit eder.
    Öncelik sırası: equity > portfolio_value > total_value > value
    """
    candidates = ["equity", "portfolio_value", "total_value", "total_equity", "value"]
    for col in candidates:
        if col in df.columns:
            return col

    # Kolonda kısmi eşleşme dene
    for col in df.columns:
        if any(k in col.lower() for k in ("equity", "portfolio", "total")):
            return col
    return None

