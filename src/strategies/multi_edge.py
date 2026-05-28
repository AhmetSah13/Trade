# -*- coding: utf-8 -*-
"""
Birden fazla araştırma stratejisinin sinyal birleşimi (OR) ve skor birleşimi (üst sınır).

Aynı OHLCV çerçevesinde alt stratejiler bağımsız çalışır; portföy seçimi mevcut top_k ile yapılır.
"""

from __future__ import annotations

from typing import Any, Dict, List, Type

import pandas as pd

from .base_strategy import BaseStrategy
from .mean_reversion import MeanReversionStrategy
from .momentum_breakout import MomentumBreakoutStrategy

# Döngüsel içe aktarım yok; run_research haritası ile uyumlu isimler
_ALT_SINIFLAR: Dict[str, Type[BaseStrategy]] = {
    "mean_reversion": MeanReversionStrategy,
    "momentum_breakout": MomentumBreakoutStrategy,
}


class MultiEdgeStrategy(BaseStrategy):
    """
    YAML kökünde `multi_strategies: { strateji_adi: { ... } }` beklenir.
    Üst düzey (birleşik) cfg alt anahtarlarla birleştirilir; `multi_strategies` alt örneklere verilmez.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        ham = dict(config)
        ham.pop("multi_strategies", None)
        ozellikler = config.get("multi_strategies")
        if not isinstance(ozellikler, dict) or not ozellikler:
            raise ValueError("multi_strategies: en az bir alt strateji tanımlı olmalı")
        self._altlar: List[BaseStrategy] = []
        for ad, alt_cfg in ozellikler.items():
            if ad not in _ALT_SINIFLAR:
                raise ValueError(f"Bilinmeyen alt strateji: {ad}")
            birlesik = {**ham, **(alt_cfg if isinstance(alt_cfg, dict) else {})}
            birlesik.pop("multi_strategies", None)
            self._altlar.append(_ALT_SINIFLAR[ad](birlesik))

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        sinyal_toplam = None
        for alt in self._altlar:
            parca = alt.generate_signals(df.copy())
            s = parca["signal"].astype(int)
            sinyal_toplam = s if sinyal_toplam is None else (sinyal_toplam | s)
        out["signal"] = sinyal_toplam.fillna(0).astype(int)
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "signal" not in out.columns:
            out = self.generate_signals(out)
        skorlar = []
        for alt in self._altlar:
            parca = alt.generate_signals(df.copy())
            parca = alt.compute_score(parca)
            skorlar.append(parca["score"])
        birlesik_skor = pd.concat(skorlar, axis=1).max(axis=1)
        out["score"] = birlesik_skor.fillna(0.0)
        return out
