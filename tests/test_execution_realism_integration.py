# -*- coding: utf-8 -*-
"""
Phase 6: Execution realism entegrasyon testleri.
Slippage, komisyon ve likidite kısıtının execution_log ve summary'ye yansıması.
Monkeypatch ile fiyat/hacim verisi; ağ çağrısı yok.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import pytest

from src.daily_pipeline_runner import build_daily_summary
from src.execution_simulator import (
    run_execution_simulation,
    write_outputs as execution_write_outputs,
)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _make_signals(ticker: str, signal_date: str, ranking_score: float = 10.0) -> pd.DataFrame:
    return pd.DataFrame([{"ticker": ticker, "signal_date": signal_date, "ranking_score": ranking_score}])


def _make_risk_approve(ticker: str, position_weight: float = 0.2) -> pd.DataFrame:
    return pd.DataFrame([{
        "ticker": ticker, "decision": "APPROVE", "reason": "OK",
        "ranking_score": 10.0, "position_weight_assumed": position_weight,
    }])


def _make_fake_ohlcv(
    ticker: str,
    exec_date: str,
    open_price: float = 100.0,
    close_price: float = 101.0,
    volume: float = 1_000_000.0,
) -> Dict[str, pd.DataFrame]:
    idx = pd.DatetimeIndex(pd.to_datetime([exec_date]))
    df = pd.DataFrame({
        "Open": [open_price],
        "Close": [close_price],
        "Volume": [volume],
    }, index=idx)
    return {ticker: df}


def test_slippage_and_commission_produce_adjusted_execution_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Slippage ve komisyon açıkken execution_log'da raw_fill_price, effective_fill_price,
    commission_cost, notional dolu olur; fill_price = effective_fill_price.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "latest_signals.csv", _make_signals("AAPL", "2026-03-13"))
    _write_csv(state_dir / "latest_risk_checks.csv", _make_risk_approve("AAPL"))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]))
    _write_csv(state_dir / "portfolio_guardrail_checks.csv", pd.DataFrame([{
        "ticker": "AAPL", "guardrail_decision": "ALLOW", "guardrail_reason": "",
    }]))

    def fake_fetch(_tickers: List[str], _period: str) -> Dict[str, pd.DataFrame]:
        return _make_fake_ohlcv("AAPL", "2026-03-14", open_price=100.0, volume=10_000_000.0)

    import src.execution_simulator as es
    monkeypatch.setattr(es, "_fetch_price_data_for_tickers", fake_fetch)

    order_log, execution_log, _, metadata = run_execution_simulation(
        state_dir, period="2mo",
        slippage_bps=10.0,
        commission_fixed=1.0,
        commission_bps=5.0,
    )
    execution_write_outputs(state_dir, order_log, execution_log)

    assert not execution_log.empty
    row = execution_log[execution_log["ticker"] == "AAPL"].iloc[0]
    assert row["execution_status"] == "FILLED"
    assert float(row["raw_fill_price"]) == 100.0
    assert float(row["effective_fill_price"]) == 100.1
    assert float(row["fill_price"]) == 100.1
    assert float(row["commission_cost"]) == 1.0 + (row["notional"] * 5 / 10_000)
    assert row["slippage_bps"] == 10.0
    assert metadata["simulated_commission_total"] >= 1.0
    assert metadata["simulated_notional_total"] > 0


def test_liquidity_failure_prevents_fill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    İstenen hisse günlük hacmin max_participation_rate'inden fazlaysa FAILED_LIQUIDITY;
    execution_status = FAILED_LIQUIDITY, summary'de simulated_liquidity_fail_count artar.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "latest_signals.csv", _make_signals("AAPL", "2026-03-13"))
    _write_csv(state_dir / "latest_risk_checks.csv", _make_risk_approve("AAPL"))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]))
    _write_csv(state_dir / "portfolio_guardrail_checks.csv", pd.DataFrame([{
        "ticker": "AAPL", "guardrail_decision": "ALLOW", "guardrail_reason": "",
    }]))

    # Çok düşük hacim: 1000 * 0.1 = 100 hisse izin; equal_weight 100k/5 = 20k allocation → 200 hisse istenir → fail
    def fake_fetch(_tickers: List[str], _period: str) -> Dict[str, pd.DataFrame]:
        return _make_fake_ohlcv("AAPL", "2026-03-14", open_price=100.0, volume=1_000.0)

    import src.execution_simulator as es
    monkeypatch.setattr(es, "_fetch_price_data_for_tickers", fake_fetch)

    _, execution_log, _, metadata = run_execution_simulation(
        state_dir, period="2mo",
        max_participation_rate=0.1,
        liquidity_policy="fail",
    )
    execution_write_outputs(state_dir, pd.DataFrame(), execution_log)

    row = execution_log[execution_log["ticker"] == "AAPL"].iloc[0]
    assert row["execution_status"] == "FAILED_LIQUIDITY"
    assert metadata["total_failed_liquidity"] == 1

    summary_row, _, _, _, exec_df = build_daily_summary(state_dir)
    assert summary_row["simulated_liquidity_fail_count"] == 1
    assert exec_df.iloc[0]["execution_status"] == "FAILED_LIQUIDITY"


def test_summary_reflects_commission_and_notional(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Summary satırında simulated_commission_total ve simulated_notional_total dolu olur."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "latest_signals.csv", _make_signals("AAPL", "2026-03-13"))
    _write_csv(state_dir / "latest_risk_checks.csv", _make_risk_approve("AAPL"))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]))
    _write_csv(state_dir / "portfolio_guardrail_checks.csv", pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW", "guardrail_reason": ""}]))

    def fake_fetch(_tickers: List[str], _period: str) -> Dict[str, pd.DataFrame]:
        return _make_fake_ohlcv("AAPL", "2026-03-14", open_price=50.0, volume=10_000_000.0)

    import src.execution_simulator as es
    monkeypatch.setattr(es, "_fetch_price_data_for_tickers", fake_fetch)

    _, execution_log, _, _ = run_execution_simulation(
        state_dir, period="2mo", commission_fixed=2.0, commission_bps=10.0,
    )
    execution_write_outputs(state_dir, pd.DataFrame(columns=["ticker"]), execution_log)

    summary_row, _, _, _, _ = build_daily_summary(state_dir)
    assert summary_row["simulated_fills_count"] == 1
    assert summary_row["simulated_commission_total"] >= 2.0
    assert summary_row["simulated_notional_total"] > 0
