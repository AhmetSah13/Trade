from __future__ import annotations

"""
DEPRECATION NOTICE
──────────────────
Bu dosyadaki değerler artık iki ayrı kaynakta yönetiliyor:

  - Strateji parametreleri → configs/baseline.yaml
  - Path sabitleri         → config/paths.py

Mevcut kod buradan import etmeye devam edebilir (geriye dönük uyumluluk).
Yeni kod yazarken yukarıdaki kaynakları kullan.
Tam migration tamamlandığında bu dosya kaldırılacak.
"""

"""
Genel proje ayarları ve varsayılan parametreler.
Bu dosyadaki değerler, basit bir MVP için makul ve okunabilir tutulmuştur.
"""

from dataclasses import dataclass
from typing import Optional
from typing import Optional


@dataclass(frozen=True)
class DataSettings:
    """Veri indirme ve indikatör ayarları."""

    default_period: str = "6mo"
    sma_short_window: int = 20
    sma_long_window: int = 50
    rsi_period: int = 14
    volume_avg_window: int = 20
    breakout_lookback: int = 20  # kırılma için bakılacak gün sayısı
    volume_spike_multiplier: float = 2.0  # volume_spike: Volume > multiplier × PrevAvgVolume20


@dataclass(frozen=True)
class ScoringSettings:
    """Sinyal puanlama ayarları."""

    breakout_score: int = 4
    volume_spike_score: int = 3
    rsi_oversold_score: int = 2
    trend_confirmation_score: int = 3


@dataclass(frozen=True)
class BacktestSettings:
    """Basit strateji geriye dönük test ayarları."""

    holding_days: int = 10
    stop_loss: float = 0.05  # yüzde 5
    commission_per_trade: float = 0.001  # her işlem için sabit komisyon (sermayenin yaklaşık %0.1'i)
    slippage_pct: float = 0.0005  # giriş ve çıkış fiyatına uygulanacak küçük slipaj yüzdesi
    strategy_mode: str = "breakout_volume_trend"  # giriş kuralı varyantı


@dataclass(frozen=True)
class ExitSettings:
    """Çıkış stratejisi çerçevesi — exit_mode ve parametreleri."""

    exit_mode: str = "momentum_sma20"
    atr_period: int = 14
    atr_multiplier: float = 2.0
    exit_lookback: int = 10  # n_day_low_exit için
    take_profit_pct: Optional[float] = None  # take_profit_stop_loss modunda kullanılır


# Strateji modları: hangi sinyal kombinasyonu giriş tetikler.
VALID_STRATEGY_MODES = (
    "breakout_only",
    "breakout_and_trend",
    "breakout_and_volume",
    "volume_and_trend",
    "breakout_volume_trend",
    "breakout_volume_confirmed",   # breakout + volume + next-bar close above breakout level
    "breakout_volume_low_vol",     # breakout + volume + rolling vol not abnormally high
    "breakout_volume_semis_cycle",  # breakout + volume + SMH > SMA200 (sector expansion)
    "breakout_volume_trailing_stop",  # aynı giriş, çıkış: trailing stop %7
    "breakout_volume_atr_stop",       # aynı giriş, çıkış: entry - 2*ATR14
    "breakout_volume_momentum_exit",  # aynı giriş, çıkış: close < SMA20
    "breakout_volume_momentum_exit_semis_cycle",  # giriş: breakout + volume + SMH > SMA200; çıkış: close < SMA20
    "breakout_volume_momentum_exit_smh50",        # giriş: breakout + volume + SMH > SMA50; çıkış: close < SMA20
    "breakout_volume_momentum_exit_spy200",       # giriş: breakout + volume + SPY > SMA200; çıkış: close < SMA20
    "breakout_volume_momentum_exit_alpha_v1",     # rejim (SPY>SMA50) + vol bandı + RS/momentum kalite
    "alpha_pead_v1",  # PEAD-proksi: gap + hacim oranı + önceki bar tepesi üstü kapanış
)


# Çıkış modları: strateji/discretionary çıkış kuralları (koruyucu stop ayrı değerlendirilir).
VALID_EXIT_MODES = (
    "momentum_sma20",       # close < SMA20 (mevcut momentum exit)
    "time_exit",            # sadece max holding_days
    "atr_trailing",         # ATR çarpanlı trailing stop
    "n_day_low_exit",       # close < rolling N-gün low
    "take_profit_stop_loss",  # sabit take_profit_pct + stop_loss
    "hybrid_momentum_time",  # close < SMA20 VEYA holding_days
)

DATA_SETTINGS = DataSettings()
SCORING_SETTINGS = ScoringSettings()
BACKTEST_SETTINGS = BacktestSettings()
EXIT_SETTINGS = ExitSettings()

