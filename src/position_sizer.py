# -*- coding: utf-8 -*-
"""
Position Sizing Engine (Phase 3.5).

Modüler pozisyon büyüklüğü: fixed_notional, equal_weight, active_slot_equal_weight.
Sizing policy ile muhasebe ayrımı; saf fonksiyonlar, test edilebilir.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

# Sizing modları
SIZING_MODE_FIXED_NOTIONAL = "fixed_notional"
SIZING_MODE_EQUAL_WEIGHT = "equal_weight"
SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT = "active_slot_equal_weight"
DEFAULT_SIZING_MODE = SIZING_MODE_EQUAL_WEIGHT
DEFAULT_FIXED_NOTIONAL = 10_000.0


def resolve_target_weight(
    position_weight: Optional[float],
    max_positions: int,
) -> float:
    """
    Geçerli target_weight döndürür: position_weight verilmiş ve 0<w<=1 ise onu,
    değilse 1/max_positions.
    """
    if max_positions <= 0:
        return 0.0
    if position_weight is not None:
        try:
            w = float(position_weight)
            if 0 < w <= 1:
                return w
        except (TypeError, ValueError):
            pass
    return 1.0 / max_positions


def compute_allocation(
    sizing_mode: str,
    current_equity: float,
    max_positions: int,
    current_open_positions: int = 0,
    fixed_notional: Optional[float] = None,
    target_weight: Optional[float] = None,
) -> float:
    """
    Sizing moduna göre allocation (dolar) hesaplar.
    """
    if sizing_mode == SIZING_MODE_FIXED_NOTIONAL:
        if fixed_notional is not None and float(fixed_notional) > 0:
            return float(fixed_notional)
        return float(DEFAULT_FIXED_NOTIONAL)
    if sizing_mode == SIZING_MODE_EQUAL_WEIGHT:
        tw = resolve_target_weight(target_weight, max_positions)
        return current_equity * tw if current_equity > 0 else 0.0
    if sizing_mode == SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT:
        if max_positions <= 0 or current_equity <= 0:
            return 0.0
        return current_equity / max_positions
    # Bilinmeyen mod: equal_weight fallback
    tw = resolve_target_weight(target_weight, max_positions)
    return current_equity * tw if current_equity > 0 else 0.0


def compute_shares_from_allocation(allocation: float, entry_price: float) -> float:
    """allocation ve entry_price ile shares; entry_price <= 0 veya allocation <= 0 ise 0."""
    if entry_price is None or float(entry_price) <= 0:
        return 0.0
    if allocation is None or float(allocation) <= 0:
        return 0.0
    return float(allocation) / float(entry_price)


def compute_position_size(
    entry_price: float,
    current_equity: float,
    sizing_mode: str,
    max_positions: int,
    current_open_positions: int = 0,
    position_weight: Optional[float] = None,
    fixed_notional: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tek pozisyon için allocation, shares ve kullanılan parametreleri döndürür.
    Döndürür: allocation, shares, target_weight_used, sizing_mode_used.
    entry_price <= 0 veya allocation <= 0 ise shares = 0; hata fırlatmaz.
    """
    try:
        entry = float(entry_price)
        equity = float(current_equity)
    except (TypeError, ValueError):
        return {
            "allocation": 0.0,
            "shares": 0.0,
            "target_weight_used": 0.0,
            "sizing_mode_used": sizing_mode or DEFAULT_SIZING_MODE,
        }
    target_weight_used = resolve_target_weight(position_weight, max_positions)
    allocation = compute_allocation(
        sizing_mode or DEFAULT_SIZING_MODE,
        equity,
        max_positions,
        current_open_positions=current_open_positions,
        fixed_notional=fixed_notional,
        target_weight=position_weight,
    )
    shares = compute_shares_from_allocation(allocation, entry)
    return {
        "allocation": allocation,
        "shares": shares,
        "target_weight_used": target_weight_used,
        "sizing_mode_used": sizing_mode or DEFAULT_SIZING_MODE,
    }
