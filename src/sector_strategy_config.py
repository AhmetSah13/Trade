from __future__ import annotations

"""
Sektör/evren bazlı strateji konfigürasyonu.

Bu modül, universe_name -> strateji ayarları eşlemesini içerir.
Amaç, canlı işlem değil; araştırma ve backtest katmanına basit,
okunabilir, kural tabanlı bir "sektör-spesifik strateji" katmanı eklemektir.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class SectorStrategyConfig:
    """Tek bir universe/sektör için strateji ayarlarını temsil eder."""

    strategy_mode: str
    holding_days: int
    stop_loss: float


# Varsayılan (fallback) strateji:
DEFAULT_STRATEGY = SectorStrategyConfig(
    strategy_mode="breakout_volume_trend",
    holding_days=5,
    stop_loss=0.05,
)


# Universe adı (örn. "semiconductors", "tech", "finance") -> SectorStrategyConfig
UNIVERSE_STRATEGY_MAP: Dict[str, SectorStrategyConfig] = {
    # Örneğin, yapılan universe deneylerinde "semiconductors" için
    # breakout_and_volume + 7 gün + %5 stop-loss iyi davranmışsa:
    "semiconductors": SectorStrategyConfig(
        strategy_mode="breakout_and_volume",
        holding_days=7,
        stop_loss=0.05,
    ),
    # Diğer tüm universeler şu an için DEFAULT_STRATEGY'yi kullanır.
}


def get_strategy_for_universe(universe_name: str) -> SectorStrategyConfig:
    """
    Verilen universe/sektör adı için strateji konfigürasyonunu döndürür.
    Haritada yoksa DEFAULT_STRATEGY kullanılır.
    """
    key = (universe_name or "").strip().lower()
    cfg = UNIVERSE_STRATEGY_MAP.get(key)
    if cfg is None:
        return DEFAULT_STRATEGY
    return cfg

