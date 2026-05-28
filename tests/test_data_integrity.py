# -*- coding: utf-8 -*-
from __future__ import annotations

import logging

from src.daily_signal_generator import _resolve_regime_pass, _resolve_relative_strength_pass


def test_relative_strength_missing_column_fails_closed_and_logs(caplog) -> None:
    row = {"ticker": "AAPL"}
    with caplog.at_level(logging.WARNING):
        out = _resolve_relative_strength_pass(row, "rs_6m_positive")
    assert out is False
    assert "relative_strength kolonu bulunamadi" in caplog.text


def test_relative_strength_existing_column_keeps_behavior() -> None:
    row_true = {"rs_6m_positive": True}
    row_false = {"rs_6m_positive": False}
    assert _resolve_relative_strength_pass(row_true, "rs_6m_positive") is True
    assert _resolve_relative_strength_pass(row_false, "rs_6m_positive") is False
    assert _resolve_relative_strength_pass({}, "none") is True


def test_market_regime_missing_column_keeps_fail_closed_behavior() -> None:
    row = {"ticker": "MSFT"}
    assert _resolve_regime_pass(row, "spy_above_sma200") is False
