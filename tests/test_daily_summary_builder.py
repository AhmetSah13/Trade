# -*- coding: utf-8 -*-
"""
build_daily_summary (daily_pipeline_runner) için unit testler.
state_dir altındaki CSV'leri okuyup özet döndürür; ağ/veri çekimi yok.

Uyarlama notları:
- build_daily_summary(state_dir: Path) tek argüman alıyor; tüm veriyi state_dir altındaki CSV'lerden okuyor.
- Dönüş: (summary_row, sig_df, risk_df, order_df, exec_df) beşlisi.
- requested_date build_daily_summary içinde set edilmiyor (None); main() sonradan atıyor; testte anahtar varlığı doğrulanıyor.
- Tüm testler pure unit; tmp_path ile geçici dizin, _write_csv ile fixture yazılıyor.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.daily_pipeline_runner import build_daily_summary


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_build_daily_summary_with_empty_order_and_execution_logs(
    tmp_path: Path,
) -> None:
    """Order ve execution log boşsa simulated_* sayıları 0 olmalı."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame(
        columns=["ticker", "signal_date", "ranking_score"]
    ))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame(
        columns=["ticker", "decision", "reason"]
    ))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(
        columns=["ticker", "entry_date", "exit_date"]
    ))
    _write_csv(state_dir / "order_log.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(
        columns=["ticker", "execution_status"]
    ))

    summary_row, _, _, _, _ = build_daily_summary(state_dir)

    assert summary_row["simulated_orders_count"] == 0
    assert summary_row["simulated_fills_count"] == 0
    assert summary_row["simulated_failed_count"] == 0


def test_build_daily_summary_counts_filled_and_failed_executions_correctly(
    tmp_path: Path,
) -> None:
    """Execution log doluysa FILLED ve FILLED olmayan sayıları doğru hesaplanmalı."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame([
        {"ticker": "AAPL", "signal_date": "2026-03-15", "ranking_score": 10.0},
    ]))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame([
        {"ticker": "AAPL", "decision": "APPROVE", "reason": "OK"},
    ]))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(
        columns=["ticker", "entry_date", "exit_date"]
    ))
    _write_csv(state_dir / "order_log.csv", pd.DataFrame([
        {"ticker": "AAPL"},
        {"ticker": "MSFT"},
    ]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame([
        {"ticker": "AAPL", "execution_status": "FILLED"},
        {"ticker": "MSFT", "execution_status": "FAILED_DATA"},
        {"ticker": "NVDA", "execution_status": "SKIPPED"},
    ]))

    summary_row, _, _, _, _ = build_daily_summary(state_dir)

    assert summary_row["simulated_orders_count"] == 2
    assert summary_row["simulated_fills_count"] == 1
    assert summary_row["simulated_failed_count"] == 2


def test_build_daily_summary_preserves_requested_date_key(tmp_path: Path) -> None:
    """summary_row içinde 'requested_date' anahtarı bulunur; build_daily_summary None atar, main sonradan doldurur."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame(
        columns=["ticker", "signal_date", "ranking_score"]
    ))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame(
        columns=["ticker", "decision", "reason"]
    ))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(
        columns=["ticker", "entry_date", "exit_date"]
    ))
    _write_csv(state_dir / "order_log.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(
        columns=["ticker", "execution_status"]
    ))

    summary_row, _, _, _, _ = build_daily_summary(state_dir)

    assert "requested_date" in summary_row
    assert summary_row["requested_date"] is None


def test_build_daily_summary_returns_five_values(tmp_path: Path) -> None:
    """build_daily_summary (summary_row, sig_df, risk_df, order_df, exec_df) beşlisi döner."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "order_log.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(
        columns=["ticker", "execution_status"]
    ))

    result = build_daily_summary(state_dir)

    assert len(result) == 5
    summary_row, sig_df, risk_df, order_df, exec_df = result
    assert isinstance(summary_row, dict)
    assert "total_signals" in summary_row
    assert "guardrail_allowed_count" in summary_row
    assert "guardrail_blocked_count" in summary_row
    assert isinstance(sig_df, pd.DataFrame)
    assert isinstance(risk_df, pd.DataFrame)
    assert isinstance(order_df, pd.DataFrame)
    assert isinstance(exec_df, pd.DataFrame)
