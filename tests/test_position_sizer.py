# -*- coding: utf-8 -*-
"""
Phase 3.5: Position Sizing Engine birim testleri.
"""

from __future__ import annotations

import pytest

from src.position_sizer import (
    SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT,
    SIZING_MODE_EQUAL_WEIGHT,
    SIZING_MODE_FIXED_NOTIONAL,
    compute_allocation,
    compute_position_size,
    compute_shares_from_allocation,
    resolve_target_weight,
)


def test_fixed_notional_sizing() -> None:
    """fixed_notional: allocation = fixed_notional, shares = allocation / entry_price."""
    out = compute_position_size(
        entry_price=50.0,
        current_equity=100_000.0,
        sizing_mode=SIZING_MODE_FIXED_NOTIONAL,
        max_positions=5,
        fixed_notional=10_000.0,
    )
    assert out["allocation"] == 10_000.0
    assert out["shares"] == 200.0  # 10000/50
    assert out["sizing_mode_used"] == SIZING_MODE_FIXED_NOTIONAL


def test_equal_weight_sizing_with_explicit_weight() -> None:
    """equal_weight + position_weight: allocation = current_equity * position_weight."""
    out = compute_position_size(
        entry_price=100.0,
        current_equity=100_000.0,
        sizing_mode=SIZING_MODE_EQUAL_WEIGHT,
        max_positions=5,
        position_weight=0.2,
    )
    assert out["allocation"] == 20_000.0
    assert out["shares"] == 200.0
    assert out["target_weight_used"] == 0.2


def test_equal_weight_sizing_without_weight_defaults_to_1_over_max_positions() -> None:
    """equal_weight, position_weight yok: target_weight = 1/max_positions."""
    out = compute_position_size(
        entry_price=100.0,
        current_equity=100_000.0,
        sizing_mode=SIZING_MODE_EQUAL_WEIGHT,
        max_positions=5,
    )
    assert out["target_weight_used"] == 0.2  # 1/5
    assert out["allocation"] == 20_000.0
    assert out["shares"] == 200.0


def test_active_slot_equal_weight_sizing() -> None:
    """active_slot_equal_weight: allocation = current_equity / max_positions."""
    out = compute_position_size(
        entry_price=40.0,
        current_equity=100_000.0,
        sizing_mode=SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT,
        max_positions=5,
    )
    assert out["allocation"] == 20_000.0  # 100k/5
    assert out["shares"] == 500.0  # 20k/40
    assert out["sizing_mode_used"] == SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT


def test_zero_or_negative_entry_price_returns_zero_shares() -> None:
    """entry_price <= 0 ise shares = 0, çökme yok."""
    for bad_price in (0.0, -1.0):
        out = compute_position_size(
            entry_price=bad_price,
            current_equity=100_000.0,
            sizing_mode=SIZING_MODE_EQUAL_WEIGHT,
            max_positions=5,
            position_weight=0.2,
        )
        assert out["shares"] == 0.0
    assert compute_shares_from_allocation(10_000.0, 0.0) == 0.0
    assert compute_shares_from_allocation(10_000.0, -5.0) == 0.0


def test_zero_allocation_returns_zero_shares() -> None:
    """allocation <= 0 veya current_equity=0 ile allocation 0 ise shares = 0."""
    out = compute_position_size(
        entry_price=100.0,
        current_equity=0.0,
        sizing_mode=SIZING_MODE_EQUAL_WEIGHT,
        max_positions=5,
    )
    assert out["allocation"] == 0.0
    assert out["shares"] == 0.0
    assert compute_shares_from_allocation(0.0, 100.0) == 0.0
    assert compute_shares_from_allocation(-100.0, 100.0) == 0.0


def test_resolve_target_weight() -> None:
    """resolve_target_weight: geçerli weight veya 1/max_positions."""
    assert resolve_target_weight(0.25, 4) == 0.25
    assert resolve_target_weight(None, 5) == 0.2
    assert resolve_target_weight(0.0, 5) == 0.2
    assert resolve_target_weight(1.5, 5) == 0.2
    assert resolve_target_weight(0.1, 10) == 0.1


def test_compute_allocation_modes() -> None:
    """compute_allocation her mod için doğru allocation döndürür."""
    assert compute_allocation(
        SIZING_MODE_FIXED_NOTIONAL, 100_000.0, 5, fixed_notional=15_000.0
    ) == 15_000.0
    assert compute_allocation(
        SIZING_MODE_EQUAL_WEIGHT, 100_000.0, 5, target_weight=0.2
    ) == 20_000.0
    assert compute_allocation(
        SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT, 100_000.0, 5
    ) == 20_000.0
