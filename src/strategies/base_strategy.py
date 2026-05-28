# -*- coding: utf-8 -*-
"""Tüm araştırma stratejileri için soyut taban."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import pandas as pd


class BaseStrategy(ABC):
    """Konfigürasyon + sinyal ve skor üretimi."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        df: OHLCV + araştırma indikatörleri (SMA, ATR, ...).
        Döner: signal kolonu (1/0) eklenmiş kopya.
        """

    @abstractmethod
    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sinyal sıralaması veya rapor için skor kolonu."""
