"""
Strateji versiyonlama modülü.

Amaç:
- Sinyal/giriş/backtest mantığında yapılan değişiklikleri tek bir yerden versiyonlamak,
- Araştırma çıktılarında ve tezlerde hangi versiyonun kullanıldığını kaydetmek.

Versiyon değerleri manuel güncellenir; dinamik veya otomatik bir sistem yoktur.
"""

from __future__ import annotations

from typing import Dict

# Bu projedeki mevcut strateji/sinyal/backtest mantığının versiyon etiketleri.
# Mantıksal bir değişiklik yaptığınızda bu değerleri elle artırın.

STRATEGY_VERSION = "1.0"
SIGNAL_SCHEMA_VERSION = "1.0"
BACKTEST_ENGINE_VERSION = "1.0"


def get_strategy_version() -> str:
    return STRATEGY_VERSION


def get_signal_schema_version() -> str:
    return SIGNAL_SCHEMA_VERSION


def get_backtest_engine_version() -> str:
    return BACKTEST_ENGINE_VERSION


def get_version_bundle() -> Dict[str, str]:
    """
    Tüm versiyon etiketlerini tek bir sözlükte döndürür.
    """
    return {
        "strategy_version": STRATEGY_VERSION,
        "signal_schema_version": SIGNAL_SCHEMA_VERSION,
        "backtest_engine_version": BACKTEST_ENGINE_VERSION,
    }

