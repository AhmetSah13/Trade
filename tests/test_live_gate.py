import unittest

from src.live_gate import (
    LiveGateConfig,
    LiveGateMetrics,
    decide_live_gate,
    NA,
)


class LiveGateDecisionTests(unittest.TestCase):
    def _base_cfg(self) -> LiveGateConfig:
        return LiveGateConfig(
            min_paper_days=30,
            min_paper_trades=50,
            min_paper_excess_vs_spy=0.0,
            max_paper_drawdown=0.30,
            min_paper_win_rate=0.50,
            max_backtest_paper_excess_gap=0.10,
            min_signal_quality_status="WATCH",
            block_if_signal_quality_suspend=True,
            block_if_trading_paused=True,
            block_if_manual_override_active=True,
            require_phase1_pass=False,
            allow_phase1_watch=True,
            block_if_insufficient_paper_sample=False,
        )

    def _empty_metrics(self) -> LiveGateMetrics:
        return LiveGateMetrics()

    def test_blocked_when_trading_paused(self) -> None:
        cfg = self._base_cfg()
        m = self._empty_metrics()
        m.trading_paused = True
        status, eligible, blocking, warnings, _ = decide_live_gate(m, cfg, [])
        self.assertEqual(status, "BLOCKED")
        self.assertFalse(eligible)
        self.assertTrue(blocking)

    def test_eligible_when_core_ok_and_no_blocking(self) -> None:
        cfg = self._base_cfg()
        m = self._empty_metrics()
        m.paper_duration_days = 40
        m.paper_trade_count = 80
        m.paper_excess_vs_spy = 0.05
        m.paper_max_drawdown = -0.10
        status, eligible, blocking, warnings, _ = decide_live_gate(m, cfg, [])
        self.assertEqual(status, "ELIGIBLE_FOR_SMALL_LIVE")
        self.assertTrue(eligible)
        self.assertFalse(blocking)

    def test_not_eligible_when_core_not_ok_and_excess_negative(self) -> None:
        cfg = self._base_cfg()
        m = self._empty_metrics()
        m.paper_duration_days = 40
        m.paper_trade_count = 80
        m.paper_excess_vs_spy = -0.02
        m.paper_max_drawdown = -0.10
        status, eligible, blocking, warnings, _ = decide_live_gate(m, cfg, [])
        self.assertEqual(status, "NOT_ELIGIBLE")
        self.assertFalse(eligible)
        self.assertFalse(blocking)

    def test_insufficient_sample_no_block_when_config_false(self) -> None:
        cfg = self._base_cfg()
        cfg.block_if_insufficient_paper_sample = False
        m = self._empty_metrics()
        m.paper_duration_days = 10
        m.paper_trade_count = 20
        m.paper_excess_vs_spy = 0.05
        m.paper_max_drawdown = -0.05
        status, eligible, blocking, warnings, _ = decide_live_gate(m, cfg, [])
        self.assertNotEqual(status, "BLOCKED")
        self.assertFalse(eligible)
        self.assertFalse(blocking)
        self.assertIn("insufficient_paper_sample", " ".join(warnings))

    def test_insufficient_sample_block_when_config_true(self) -> None:
        cfg = self._base_cfg()
        cfg.block_if_insufficient_paper_sample = True
        m = self._empty_metrics()
        m.paper_duration_days = 10
        m.paper_trade_count = 20
        m.paper_excess_vs_spy = 0.05
        m.paper_max_drawdown = -0.05
        status, eligible, blocking, warnings, _ = decide_live_gate(m, cfg, [])
        self.assertEqual(status, "BLOCKED")
        self.assertFalse(eligible)
        self.assertTrue(blocking)

    def test_manual_override_block_when_config_true(self) -> None:
        cfg = self._base_cfg()
        cfg.block_if_manual_override_active = True
        m = self._empty_metrics()
        m.manual_override_active = True
        status, eligible, blocking, warnings, _ = decide_live_gate(m, cfg, [])
        self.assertEqual(status, "BLOCKED")
        self.assertFalse(eligible)
        self.assertTrue(blocking)


if __name__ == "__main__":
    unittest.main()

