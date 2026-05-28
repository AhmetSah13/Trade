# -*- coding: utf-8 -*-
"""
Yalnizca guclu rejimde kesit momentum; diger gunlerde tamamen nakit (sinyal yok).

Rejim: MarketRegimeFilter (trend_ok ve vol_ok -> regime_ok):
- bench_Close > bench_SMA100, SMA100 egimi > 0, ATR yuzdelik < esik (shift(1) ile).
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from .base_strategy import BaseStrategy
from .cross_sectional_momentum import CrossSectionalMomentumStrategy


class RegimeMomentumStrategy(BaseStrategy):
    """Ic olarak CrossSectionalMomentumStrategy; her zaman use_regime_filter acik."""

    def __init__(self, config: Dict):
        super().__init__(config)
        alt = dict(config)
        alt["use_regime_filter"] = True
        alt["use_market_regime_filter"] = False
        self._momentum = CrossSectionalMomentumStrategy(alt)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._momentum.generate_signals(df)

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._momentum.compute_score(df)

    def generate_signals_universe(
        self, veri: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        return self._momentum.generate_signals_universe(veri)
