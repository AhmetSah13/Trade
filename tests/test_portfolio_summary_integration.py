# -*- coding: utf-8 -*-
"""
Portfolio summary ve report entegrasyon testleri (Phase 3.1).
build_daily_summary portfolio_state okuması, rapor Portfolio Summary bölümü, reset-state portföy dosyaları.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.daily_pipeline_runner import build_daily_summary, write_daily_pipeline_outputs


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_build_daily_summary_reads_portfolio_state(tmp_path: Path) -> None:
    """portfolio_state.csv mevcutsa summary_row portföy alanlarını doğru içerir."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame(columns=["ticker", "signal_date"]))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame(columns=["ticker", "decision"]))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "order_log.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(columns=["ticker", "execution_status"]))
    _write_csv(
        state_dir / "portfolio_state.csv",
        pd.DataFrame([{
            "cash_balance": 80_000.0,
            "invested_capital": 20_000.0,
            "total_equity": 100_000.0,
            "realized_pnl": 500.0,
            "unrealized_pnl": -200.0,
            "open_positions_count": 2,
        }]),
    )

    summary_row, _, _, _, _ = build_daily_summary(state_dir)

    assert summary_row.get("portfolio_cash") == 80_000.0
    assert summary_row.get("portfolio_invested") == 20_000.0
    assert summary_row.get("portfolio_equity") == 100_000.0
    assert summary_row.get("portfolio_realized_pnl") == 500.0
    assert summary_row.get("portfolio_unrealized_pnl") == -200.0
    assert summary_row.get("portfolio_positions_count") in (2, 2.0)


def test_build_daily_summary_handles_missing_portfolio_state(tmp_path: Path) -> None:
    """portfolio_state.csv yoksa summary yine çalışır ve portföy alanları None olur."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "order_log.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(columns=["ticker", "execution_status"]))
    # portfolio_state.csv yok

    summary_row, _, _, _, _ = build_daily_summary(state_dir)

    assert summary_row.get("portfolio_cash") is None
    assert summary_row.get("portfolio_invested") is None
    assert summary_row.get("portfolio_equity") is None
    assert summary_row.get("portfolio_realized_pnl") is None
    assert summary_row.get("portfolio_unrealized_pnl") is None
    assert summary_row.get("portfolio_positions_count") is None
    assert summary_row.get("simulated_orders_count") is not None


def test_report_contains_portfolio_section(tmp_path: Path) -> None:
    """write_daily_pipeline_outputs raporu 'Portfolio Summary' bölümünü içerir."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_row = {
        "effective_date": None,
        "total_signals": 0,
        "open_positions_after": 0,
        "total_closed_trades": 0,
        "simulated_orders_count": 0,
        "simulated_fills_count": 0,
        "simulated_failed_count": 0,
        "approved_signal_count": 0,
        "rejected_signal_count": 0,
        "portfolio_cash": 100_000.0,
        "portfolio_invested": 20_000.0,
        "portfolio_equity": 120_000.0,
        "portfolio_realized_pnl": 0.0,
        "portfolio_unrealized_pnl": 0.0,
        "portfolio_positions_count": 2,
    }
    sig_df = pd.DataFrame(columns=["ticker"])
    risk_df = pd.DataFrame(columns=["ticker", "decision", "reason"])
    order_df = pd.DataFrame(columns=["ticker"])
    exec_df = pd.DataFrame(columns=["ticker", "execution_status"])

    write_daily_pipeline_outputs(
        state_dir=state_dir,
        summary_row=summary_row,
        sig_df=sig_df,
        risk_df=risk_df,
        order_df=order_df,
        exec_df=exec_df,
        output_report=report_path,
    )

    report_text = report_path.read_text(encoding="utf-8")
    assert "Portfolio Summary" in report_text
    assert "Cash: 100000" in report_text or "100000" in report_text
    assert "Open Positions: 2" in report_text


def test_reset_state_removes_portfolio_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--reset-state ile portfolio_state.csv, daily_equity_curve.csv, position_pnl_snapshot.csv silinir."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "portfolio_state.csv").write_text("cash_balance,invested_capital\n100000,0\n")
    (state_dir / "daily_equity_curve.csv").write_text("date,equity\n2026-03-01,100000\n")
    (state_dir / "position_pnl_snapshot.csv").write_text("ticker,shares\nAAPL,100\n")
    (state_dir / "open_positions.csv").write_text("ticker\n")
    (state_dir / "trade_history.csv").write_text("ticker\n")
    (state_dir / "latest_signals.csv").write_text("ticker\n")
    (state_dir / "latest_actions.csv").write_text("ticker\n")
    (state_dir / "daily_portfolio_snapshot.csv").write_text("date\n")

    import src.paper_trading_tracker as pt
    monkeypatch.setattr(pt, "load_strategy_data", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        "sys.argv",
        ["paper_trading_tracker", "--reset-state", "--state-dir", str(state_dir)],
    )
    pt.main()

    assert not (state_dir / "portfolio_state.csv").exists()
    assert not (state_dir / "daily_equity_curve.csv").exists()
    assert not (state_dir / "position_pnl_snapshot.csv").exists()


def test_build_daily_summary_reads_portfolio_exposure_fields(tmp_path: Path) -> None:
    """portfolio_state.csv exposure kolonları summary_row'a okunur."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "order_log.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(columns=["ticker", "execution_status"]))
    _write_csv(
        state_dir / "portfolio_state.csv",
        pd.DataFrame([{
            "cash_balance": 60_000.0,
            "total_equity": 100_000.0,
            "gross_exposure": 40_000.0,
            "invested_ratio": 0.4,
            "cash_ratio": 0.6,
            "utilization_ratio": 0.4,
            "largest_position_value": 25_000.0,
            "largest_position_weight": 0.25,
            "average_position_value": 20_000.0,
        }]),
    )

    summary_row, _, _, _, _ = build_daily_summary(state_dir)

    assert summary_row.get("portfolio_gross_exposure") == 40_000.0
    assert summary_row.get("portfolio_invested_ratio") == 0.4
    assert summary_row.get("portfolio_cash_ratio") == 0.6
    assert summary_row.get("portfolio_utilization_ratio") == 0.4
    assert summary_row.get("portfolio_largest_position_value") == 25_000.0
    assert summary_row.get("portfolio_largest_position_weight") in (0.25, 0.25)
    assert summary_row.get("portfolio_average_position_value") == 20_000.0


def test_report_contains_portfolio_exposure_metrics(tmp_path: Path) -> None:
    """Rapor Portfolio Summary bölümünde exposure metrikleri yer alır."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_row = {
        "effective_date": None,
        "total_signals": 0,
        "open_positions_after": 0,
        "total_closed_trades": 0,
        "simulated_orders_count": 0,
        "simulated_fills_count": 0,
        "simulated_failed_count": 0,
        "approved_signal_count": 0,
        "rejected_signal_count": 0,
        "portfolio_cash": 60_000.0,
        "portfolio_equity": 100_000.0,
        "portfolio_gross_exposure": 40_000.0,
        "portfolio_invested_ratio": 0.4,
        "portfolio_cash_ratio": 0.6,
        "portfolio_utilization_ratio": 0.4,
        "portfolio_largest_position_value": 25_000.0,
        "portfolio_largest_position_weight": 0.25,
    }
    sig_df = pd.DataFrame(columns=["ticker"])
    risk_df = pd.DataFrame(columns=["ticker", "decision", "reason"])
    order_df = pd.DataFrame(columns=["ticker"])
    exec_df = pd.DataFrame(columns=["ticker", "execution_status"])

    write_daily_pipeline_outputs(
        state_dir=state_dir,
        summary_row=summary_row,
        sig_df=sig_df,
        risk_df=risk_df,
        order_df=order_df,
        exec_df=exec_df,
        output_report=report_path,
    )

    report_text = report_path.read_text(encoding="utf-8")
    assert "Gross Exposure" in report_text
    assert "Invested Ratio" in report_text
    assert "Utilization Ratio" in report_text
    assert "Largest Position Value" in report_text
    assert "Largest Position Weight" in report_text
