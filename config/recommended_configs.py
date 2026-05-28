from __future__ import annotations

"""
Araştırma odaklı, insan tarafından seçilmiş "önerilen" strateji konfigürasyonları.

Bu dosya, canlı işlem veya garanti edilen performans iddiası içermez.
Amaç, mevcut walk-forward/stabilite testlerine göre bugün için en mantıklı
görünen birkaç konfigürasyonu açık ve okunabilir şekilde belgelemektir.
"""

# Güncel kanonik aday: exit stratejisi araştırması ve robustness testleri sonrası
RECOMMENDED_SEMICONDUCTORS_CONFIG = {
    "universe": "semiconductors",
    "strategy_mode": "breakout_volume_momentum_exit",
    "breakout_lookback": 20,
    "volume_spike_multiplier": 1.5,
    "holding_days": 7,
    "stop_loss": 0.06,
    "reason": (
        "Semiconductors evreninde breakout + volume girişi ve close < SMA20 çıkışı (momentum exit); "
        "3y/5y/10y walk-forward, evren genişlemesi ve rolling testlerinde en tutarlı validation "
        "excess ve drawdown davranışını göstermiştir."
    ),
}

# Tek kanonik referans: config/recommended_configs.py ve theses/active_thesis.yaml ile senkron tutulur
CURRENT_BEST_THESIS = {
    "name": "semiconductors_breakout_volume_momentum_exit",
    "universe": "semiconductors",
    "ticker_file": "data/tickers_semiconductors.txt",
    "strategy_mode": "breakout_volume_momentum_exit",
    "breakout_lookback": 20,
    "volume_spike_multiplier": 1.5,
    "holding_days": 7,
    "stop_loss": 0.06,
    "reason": (
        "Exit stratejisi araştırması ve robustness (rolling, evren genişlemesi, uzun geçmiş) "
        "testlerine göre güncel en güçlü aday; validation_excess_vs_spy 3y/5y/10y pozitif, "
        "rolling verdict promising."
    ),
}

