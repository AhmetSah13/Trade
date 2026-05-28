from __future__ import annotations

"""
paper_trading_pipeline global state hijyen helper'ı.

Amaç:
- Deney runner'ları `paper_trading_pipeline` içindeki global konfig değerlerini
  geçici olarak override edebilsin ve run bitince (hata olsa bile) eski değerler
  otomatik olarak geri yüklensin.

Kullanım:

from .pipeline_state_guard import temporary_pipeline_overrides

with temporary_pipeline_overrides(BREAKOUT_LOOKBACK=15, VOLUME_SPIKE_MULTIPLIER=1.0):
    run_paper_trading_pipeline(...)

Not:
- Bu modül strateji davranışını değiştirmez; sadece global state set/restore yapar.
"""

from contextlib import contextmanager
from typing import Any, Dict, Iterator


_OVERRIDABLE_KEYS = {
    "ENTRY_FILTER_MIN_RECENT_RETURN",
    "ENTRY_FILTER_BREAKOUT_BUFFER",
    "USE_SMA50_TREND_FILTER",
    "BREAKOUT_LOOKBACK",
    "VOLUME_SPIKE_MULTIPLIER",
    "MARKET_REGIME_FILTER",
    "RELATIVE_STRENGTH_FILTER",
    "TREND_QUALITY_FILTER",
    "USE_SIGNAL_QUALITY_FILTER",
    "USE_PORTFOLIO_CONSTRUCTION",
    "RANKING_MODE",
    "EXIT_MODE",
    "HOLDING_DAYS",
    "STOP_LOSS",
    "MAX_POSITIONS",
}


@contextmanager
def temporary_pipeline_overrides(overrides: Dict[str, Any]) -> Iterator[None]:
    """
    Belirtilen paper_trading_pipeline global alanlarını geçici olarak override eder.
    Çıkışta (hata olsa bile) eski değerler geri yüklenir.

    overrides: {"GLOBAL_NAME": value, ...}
    """
    import src.paper_trading_pipeline as ptp  # lokal import; modülü sadece gerektiğinde yükle

    snapshot: Dict[str, Any] = {}
    for key in _OVERRIDABLE_KEYS:
        if hasattr(ptp, key):
            snapshot[key] = getattr(ptp, key)

    # Override et
    for key, value in overrides.items():
        if hasattr(ptp, key):
            setattr(ptp, key, value)

    try:
        yield
    finally:
        # Eski state'i geri yükle
        for key, value in snapshot.items():
            setattr(ptp, key, value)

