from __future__ import annotations

"""
Sinyalleri puanlayıp toplam skor üretmekten sorumlu modül.
Sıralama (ranking) modları: portföy ve aynı gün rakip sinyallerde sıralama için sürekli skor.
"""

from typing import Dict, Optional

from config.settings import SCORING_SETTINGS


# Geçerli ranking_mode değerleri; baseline mevcut ayrık skoru kullanır.
# Yeni modlar sadece araştırma modüllerinde kullanılır; mevcut davranış korunur.
RANKING_MODES = (
    "baseline",
    "alphabetical",             # deterministik: tüm skorlar 0, sıra ticker alfabetik
    "breakout_strength",
    "volume_spike_strength",    # volume_ratio ile aynı (hacim / ortalama hacim)
    "volume_weighted",
    "composite",
    "volume_ratio",
    "momentum_strength",        # trend_strength ile aynı (close/SMA50)
    "trend_strength",
    "combined_score",           # composite_equal ile aynı (breakout+volume+trend eşit ağırlık)
    "composite_equal",
    "composite_momentum_heavy",
)


def _safe_float(x: Optional[float], default: float = 0.0) -> float:
    """NaN veya None için default döndürür (sıralamada en arkaya atmak için)."""
    if x is None:
        return default
    try:
        v = float(x)
        return default if (v != v) else v  # NaN check
    except (TypeError, ValueError):
        return default


def compute_ranking_score(
    ranking_mode: str,
    breakout_strength: Optional[float],
    volume_ratio: Optional[float],
    trend_strength: Optional[float],
    score_at_entry: int,
) -> float:
    """
    Sinyal sıralaması için sayısal skor döndürür.
    - baseline: mevcut ayrık score_at_entry (geriye dönük uyumluluk).
    - breakout_strength: score = breakout_strength
    - volume_weighted: score = breakout_strength * volume_ratio
    - composite: 0.5*breakout_strength + 0.3*volume_ratio + 0.2*trend_strength
    - volume_ratio: score = volume_ratio
    - trend_strength: score = trend_strength
    - composite_equal: (breakout_strength + volume_ratio + trend_strength) / 3
    - composite_momentum_heavy: 0.4*breakout_strength + 0.2*volume_ratio + 0.4*trend_strength
    """
    mode = (ranking_mode or "baseline").strip().lower()
    if mode == "baseline":
        return float(score_at_entry)
    if mode == "alphabetical":
        return 0.0  # Tüm adaylar aynı skor; sıra (entry_date, ticker) ile deterministik

    b = _safe_float(breakout_strength)
    v = _safe_float(volume_ratio)
    t = _safe_float(trend_strength)

    if mode == "breakout_strength":
        return b
    if mode == "volume_spike_strength":
        return v
    if mode == "momentum_strength":
        return t
    if mode == "combined_score":
        return (b + v + t) / 3.0
    if mode == "volume_weighted":
        return b * v
    if mode == "composite":
        return 0.5 * b + 0.3 * v + 0.2 * t
    if mode == "volume_ratio":
        return v
    if mode == "trend_strength":
        return t
    if mode == "composite_equal":
        return (b + v + t) / 3.0
    if mode == "composite_momentum_heavy":
        return 0.4 * b + 0.2 * v + 0.4 * t
    return float(score_at_entry)


def score_signals(signals: Dict[str, bool]) -> int:
    """
    Verilen sinyal sözlüğüne göre toplam skor hesaplar.
    Beklenen anahtarlar:
    - breakout
    - volume_spike
    - rsi_oversold
    - trend_confirmation
    """
    score = 0

    if signals.get("breakout"):
        score += SCORING_SETTINGS.breakout_score
    if signals.get("volume_spike"):
        score += SCORING_SETTINGS.volume_spike_score
    if signals.get("rsi_oversold"):
        score += SCORING_SETTINGS.rsi_oversold_score
    if signals.get("trend_confirmation"):
        score += SCORING_SETTINGS.trend_confirmation_score

    return score

