# -*- coding: utf-8 -*-
"""
Çıkış kuralı modülü için kısa smoke testleri.
Proje kökünden: python -m unittest tests.test_exit_rules
"""

from __future__ import annotations

import unittest

import pandas as pd

from src.exit_rules import (
    check_protective_stop_loss,
    check_protective_take_profit,
    evaluate_discretionary_exit,
)


class TestExitRules(unittest.TestCase):
    """exit_rules: koruyucu ve discretionary çıkış davranışı."""

    def test_protective_stop_loss_triggered(self) -> None:
        stop_triggered, price = check_protective_stop_loss(
            low_price=90.0,
            entry_price_raw=100.0,
            stop_loss=0.10,
        )
        self.assertTrue(stop_triggered)
        self.assertEqual(price, 90.0)

    def test_protective_stop_loss_not_triggered(self) -> None:
        stop_triggered, _ = check_protective_stop_loss(
            low_price=92.0,
            entry_price_raw=100.0,
            stop_loss=0.10,
        )
        self.assertFalse(stop_triggered)

    def test_protective_take_profit_triggered(self) -> None:
        tp_triggered, price = check_protective_take_profit(
            current_close=110.0,
            entry_price_raw=100.0,
            take_profit_pct=0.08,
        )
        self.assertTrue(tp_triggered)
        self.assertEqual(price, 110.0)

    def test_protective_take_profit_none(self) -> None:
        tp_triggered, _ = check_protective_take_profit(
            current_close=105.0,
            entry_price_raw=100.0,
            take_profit_pct=None,
        )
        self.assertFalse(tp_triggered)

    def test_time_exit_at_holding_days(self) -> None:
        df = pd.DataFrame({
            "Close": [100.0, 101.0, 102.0],
            "SMA20": [99.0, 99.5, 100.0],
            "Low": [99.0, 100.0, 101.0],
        })
        triggered, reason, price = evaluate_discretionary_exit(
            "time_exit",
            df,
            entry_index=0,
            current_index=2,
            entry_price_raw=100.0,
            holding_days=2,
        )
        self.assertTrue(triggered)
        self.assertEqual(reason, "time_exit")
        self.assertEqual(price, 102.0)

    def test_momentum_sma20_triggered(self) -> None:
        df = pd.DataFrame({
            "Close": [100.0, 101.0, 98.0],
            "SMA20": [99.0, 100.0, 99.5],
            "Low": [99.0, 100.0, 97.0],
        })
        triggered, reason, price = evaluate_discretionary_exit(
            "momentum_sma20",
            df,
            entry_index=0,
            current_index=2,
            entry_price_raw=100.0,
            holding_days=10,
        )
        self.assertTrue(triggered)
        self.assertEqual(reason, "momentum_sma20")
        self.assertEqual(price, 98.0)


if __name__ == "__main__":
    unittest.main()
