from __future__ import annotations

"""
Canonical Execution Policy.

Backtest, sinyal üretimi, execution simülasyonu ve raporların hepsi bu modümandaki
varsayımları referans almalıdır. Amaç: giriş/çıkış zamanlaması ve fiyat modeli için
tek ve net bir tanım sağlamak.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ExecutionPolicy:
    """
    Tekil execution politikası.

    - signal_bar: sinyalin üretildiği bar (günün kapanışı)
    - execution_bar: işlemin gerçekleştiği bar (ertesi işlem günü)
    - research_entry_model: backtest'te kullanılan giriş modeli
    - live_execution_model: günlük pipeline / execution_simulator modeli
    """

    name: str = "canonical_v1"

    # Backtest tarafı (research)
    research_entry_model: str = "next_close"  # signal bar + 1, kapanış fiyatı

    # Günlük pipeline / execution tarafı
    order_type: str = "MARKET_ON_NEXT_OPEN"
    execution_price_source_primary: str = "next_day_Open"
    execution_price_source_fallback: str = "next_day_Close"

    # Stop / exit çerçevesi (yüksek seviyede, ayrıntı exit_rules + config.settings'te)
    stop_loss_is_pct: bool = True  # entry_price_raw * (1 - stop_loss_pct)
    uses_structural_exits: bool = True  # exit_mode: momentum_sma20, n_day_low_exit, vb.
    uses_holding_days_cap: bool = True  # max holding_days


POLICY = ExecutionPolicy()


def get_execution_policy_short_description() -> str:
    """
    Raporlarda kullanılacak kısa özet cümle.
    Türkçe, tek satırlık ve insan okuyabilir olması hedeflenir.
    """
    return (
        "Giriş: sinyal sonrası **ertesi işlem günü** piyasa emri; "
        "fill fiyatı varsayılan olarak ertesi gün **açılış** (Open, "
        "veri yoksa aynı günün Close değeri). Backtest tarafında giriş "
        "modeli konservatif olarak `next_close` kullanılır; çıkışlar "
        "yüzdesel stop_loss + exit_mode (ör. momentum_sma20 / n_day_low_exit) "
        "ve maksimum holding_days ile belirlenir."
    )


def get_execution_policy_name() -> str:
    """Politika kimliği."""
    return POLICY.name


def get_research_entry_model() -> str:
    """Backtest için varsayılan entry_model."""
    return POLICY.research_entry_model


def get_order_type() -> str:
    """Execution simülasyonunda kullanılan sipariş tipi."""
    return POLICY.order_type


def get_execution_price_sources() -> tuple[str, str]:
    """(primary, fallback) execution fiyat kaynakları."""
    return POLICY.execution_price_source_primary, POLICY.execution_price_source_fallback


def format_expected_r_fields(
    stop_loss_pct: Optional[float],
) -> dict:
    """
    Expected R alanları için basit bir iskelet sözlük döndürür.

    Not: Şu anda giriş fiyatı ve hedef fiyat bar verisinden doğrudan
    hesaplanmadığı için sadece stop_distance_pct doldurulur. Diğer alanlar
    boş bırakılır; bu politika ileride genişletilebilir.
    """
    sl = float(stop_loss_pct) if stop_loss_pct is not None else None
    return {
        "planned_entry_price": None,
        "stop_distance_pct": sl,
        "target_distance_pct": None,
        "risk_reward_ratio": None,
    }

