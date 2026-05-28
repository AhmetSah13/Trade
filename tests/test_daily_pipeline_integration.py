# -*- coding: utf-8 -*-
"""
Daily pipeline integration testleri.
Signal → risk → execution → summary/state mantıksal tutarlılığını doğrular.
Gerçek proje fonksiyonları kullanılır; yalnızca dış veri çekimi monkeypatch edilir.

Kullanılan gerçek fonksiyonlar:
- execution_simulator: run_execution_simulation, write_outputs (execution_write_outputs),
  load_execution_inputs, get_approved_signals, resolve_next_execution_date, lookup_execution_price,
  build_order_log, build_execution_log (run içinde).
- daily_pipeline_runner: build_daily_summary.

Monkeypatch edilen dış bağımlılık:
- execution_simulator._fetch_price_data_for_tickers: test 1'de deterministik fiyat (Open/Close),
  test 4'te boş dict (fiyat yok → FAILED_DATA).

Test türleri:
- Tam integration (1–4): Gerçek state CSV → run_execution_simulation (+ gerekirse patch) → write_outputs
  → build_daily_summary; signal/risk/execution/summary tutarlılığı assert edilir.
- Summary consistency (5): Sadece CSV içeriği yazılıp build_daily_summary çağrılır;
  simulated_orders_count / simulated_fills_count / simulated_failed_count ile CSV sayıları karşılaştırılır.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import pytest

from src.daily_pipeline_runner import build_daily_summary
from src.execution_simulator import (
    run_execution_simulation,
    write_outputs as execution_write_outputs,
)


# -----------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# -----------------------------------------------------------------------------


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _make_signals_df(rows: List[dict]) -> pd.DataFrame:
    cols = ["ticker", "signal_date", "ranking_score"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=cols)


def _make_risk_df(rows: List[dict]) -> pd.DataFrame:
    cols = ["ticker", "decision", "reason", "ranking_score", "position_weight_assumed"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = 0.2 if c == "position_weight_assumed" else None
    return df[[c for c in cols if c in df.columns]]


def _make_open_positions_df(tickers: List[str]) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame(columns=["ticker"])
    return pd.DataFrame({"ticker": tickers})


def _make_trade_history_df(rows: Optional[List[dict]] = None) -> pd.DataFrame:
    cols = ["ticker", "entry_date", "exit_date"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


def _make_order_df(rows: List[dict]) -> pd.DataFrame:
    cols = ["ticker", "signal_date", "intended_execution_date", "order_type", "target_weight", "ranking_score", "order_status", "notes"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


def _make_execution_df(rows: List[dict]) -> pd.DataFrame:
    cols = ["ticker", "signal_date", "intended_execution_date", "actual_execution_date", "execution_status", "fill_price", "target_weight", "ranking_score", "execution_price_source", "notes"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


def _write_guardrail_checks(
    state_dir: Path,
    rows: List[dict],
) -> None:
    """portfolio_guardrail_checks.csv yazar (Phase 3.6)."""
    cols = [
        "ticker", "signal_date", "guardrail_decision", "guardrail_reason",
        "projected_allocation", "projected_position_weight",
        "projected_gross_exposure_ratio", "projected_utilization_ratio", "projected_cash_ratio",
    ]
    if not rows:
        _write_csv(state_dir / "portfolio_guardrail_checks.csv", pd.DataFrame(columns=cols))
        return
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    _write_csv(state_dir / "portfolio_guardrail_checks.csv", df[cols])


def _write_minimal_state(
    state_dir: Path,
    signals_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    open_df: pd.DataFrame,
    trade_history_df: pd.DataFrame,
) -> None:
    """State dizinine gerekli CSV'leri yazar; execution öncesi minimal state."""
    _write_csv(state_dir / "latest_signals.csv", signals_df)
    _write_csv(state_dir / "latest_risk_checks.csv", risk_df)
    _write_csv(state_dir / "open_positions.csv", open_df)
    _write_csv(state_dir / "trade_history.csv", trade_history_df)
    _write_csv(state_dir / "latest_actions.csv", pd.DataFrame(columns=["ticker", "action"]))
    _write_csv(state_dir / "daily_portfolio_snapshot.csv", pd.DataFrame(columns=["date", "equity"]))


def _make_fake_price_data(
    ticker: str,
    signal_date: str,
    next_trading_date: str,
    open_price: float = 100.0,
    close_price: float = 101.0,
) -> Dict[str, pd.DataFrame]:
    """Deterministik fiyat verisi: next_trading_date'te Open/Close ile tek satır."""
    idx = pd.DatetimeIndex(pd.to_datetime([next_trading_date]))
    df = pd.DataFrame(
        {"Open": [open_price], "Close": [close_price]},
        index=idx,
    )
    return {ticker: df}


# -----------------------------------------------------------------------------
# 1) Approved signal → order → FILLED execution
# -----------------------------------------------------------------------------


def test_integration_approved_signal_flows_to_filled_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    APPROVE edilmiş sinyal order_log'a ve FILLED execution'a akar.
    Gerçek: load_execution_inputs, get_approved_signals, resolve_next_execution_date,
    lookup_execution_price, build_order_log, build_execution_log, write_outputs, build_daily_summary.
    Monkeypatch: _fetch_price_data_for_tickers (deterministik fiyat).
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    signal_date = "2026-03-13"
    next_date = "2026-03-14"
    open_price = 175.50

    signals_df = _make_signals_df([
        {"ticker": "AAPL", "signal_date": signal_date, "ranking_score": 10.0},
    ])
    risk_df = _make_risk_df([
        {"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "ranking_score": 10.0, "position_weight_assumed": 0.2},
    ])
    open_df = _make_open_positions_df([])
    trade_history_df = _make_trade_history_df()
    _write_minimal_state(state_dir, signals_df, risk_df, open_df, trade_history_df)

    def fake_fetch(tickers: List[str], period: str) -> Dict[str, pd.DataFrame]:
        return _make_fake_price_data("AAPL", signal_date, next_date, open_price=open_price)

    import src.execution_simulator as es
    monkeypatch.setattr(es, "_fetch_price_data_for_tickers", fake_fetch)

    order_log, execution_log, _, _ = run_execution_simulation(state_dir, period="2mo")
    execution_write_outputs(state_dir, order_log, execution_log)

    assert not order_log.empty and "AAPL" in order_log["ticker"].tolist()
    assert not execution_log.empty and "AAPL" in execution_log["ticker"].tolist()
    aapl_exec = execution_log[execution_log["ticker"] == "AAPL"].iloc[0]
    assert aapl_exec["execution_status"] == "FILLED"
    assert pd.notna(aapl_exec.get("fill_price")) and float(aapl_exec["fill_price"]) == open_price

    summary_row, _, _, _, _ = build_daily_summary(state_dir)
    assert summary_row["simulated_orders_count"] == 1
    assert summary_row["simulated_fills_count"] == 1
    assert summary_row["simulated_failed_count"] == 0


# -----------------------------------------------------------------------------
# 2) Açık pozisyondaki ticker için duplicate execution oluşmaz
# -----------------------------------------------------------------------------


def test_integration_already_open_position_does_not_create_duplicate_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    open_positions'ta olan ticker get_approved_signals tarafından elenir; yeni order/fill oluşmaz.
    Gerçek: load_execution_inputs, get_approved_signals, build_order_log, build_execution_log, build_daily_summary.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    signals_df = _make_signals_df([
        {"ticker": "AAPL", "signal_date": "2026-03-15", "ranking_score": 10.0},
    ])
    risk_df = _make_risk_df([
        {"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "ranking_score": 10.0, "position_weight_assumed": 0.2},
    ])
    open_df = _make_open_positions_df(["AAPL"])
    trade_history_df = _make_trade_history_df()
    _write_minimal_state(state_dir, signals_df, risk_df, open_df, trade_history_df)

    order_log, execution_log, _, _ = run_execution_simulation(state_dir, period="2mo")
    execution_write_outputs(state_dir, order_log, execution_log)

    assert order_log.empty
    assert execution_log.empty

    summary_row, _, _, _, _ = build_daily_summary(state_dir)
    assert summary_row["simulated_orders_count"] == 0
    assert summary_row["simulated_fills_count"] == 0


# -----------------------------------------------------------------------------
# 3) REJECT edilen sinyal execution'a sızmaz
# -----------------------------------------------------------------------------


def test_integration_rejected_signal_does_not_reach_execution(
    tmp_path: Path,
) -> None:
    """
    decision=REJECT olan sinyal approved listesine girmez; order/execution boş kalır.
    Gerçek: tüm execution ve summary fonksiyonları; patch yok.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    signals_df = _make_signals_df([
        {"ticker": "AAPL", "signal_date": "2026-03-15", "ranking_score": 10.0},
    ])
    risk_df = _make_risk_df([
        {"ticker": "AAPL", "decision": "REJECT", "reason": "MAX_POSITIONS_REACHED", "ranking_score": 10.0, "position_weight_assumed": 0.2},
    ])
    open_df = _make_open_positions_df([])
    trade_history_df = _make_trade_history_df()
    _write_minimal_state(state_dir, signals_df, risk_df, open_df, trade_history_df)

    order_log, execution_log, _, _ = run_execution_simulation(state_dir, period="2mo")
    execution_write_outputs(state_dir, order_log, execution_log)

    assert order_log.empty
    assert execution_log.empty

    summary_row, _, _, _, _ = build_daily_summary(state_dir)
    assert summary_row["simulated_fills_count"] == 0
    assert "AAPL" not in (execution_log["ticker"].tolist() if not execution_log.empty else [])


# -----------------------------------------------------------------------------
# 4) Fiyat verisi yoksa FAILED_DATA ve summary tutarlı
# -----------------------------------------------------------------------------


def test_integration_failed_data_is_reflected_consistently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Approved sinyal var ama fiyat verisi yok; FAILED_DATA ve summary failed count artar.
    Gerçek: get_approved_signals, run_execution_simulation (fiyat hariç), build_daily_summary.
    Monkeypatch: _fetch_price_data_for_tickers boş döner.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    signals_df = _make_signals_df([
        {"ticker": "AAPL", "signal_date": "2026-03-15", "ranking_score": 10.0},
    ])
    risk_df = _make_risk_df([
        {"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "ranking_score": 10.0, "position_weight_assumed": 0.2},
    ])
    open_df = _make_open_positions_df([])
    trade_history_df = _make_trade_history_df()
    _write_minimal_state(state_dir, signals_df, risk_df, open_df, trade_history_df)

    def fake_fetch_empty(_tickers: List[str], _period: str) -> Dict[str, pd.DataFrame]:
        return {}

    import src.execution_simulator as es
    monkeypatch.setattr(es, "_fetch_price_data_for_tickers", fake_fetch_empty)

    order_log, execution_log, _, _ = run_execution_simulation(state_dir, period="2mo")
    execution_write_outputs(state_dir, order_log, execution_log)

    assert not execution_log.empty
    aapl_exec = execution_log[execution_log["ticker"] == "AAPL"]
    assert not aapl_exec.empty
    assert aapl_exec.iloc[0]["execution_status"] == "FAILED_DATA"

    summary_row, _, _, _, _ = build_daily_summary(state_dir)
    assert summary_row["simulated_fills_count"] == 0
    assert summary_row["simulated_failed_count"] >= 1


# -----------------------------------------------------------------------------
# 5) Summary metrikleri CSV içeriğiyle birebir tutarlı (consistency testi)
# -----------------------------------------------------------------------------


def test_integration_summary_matches_csv_contents(tmp_path: Path) -> None:
    """
    build_daily_summary dönüşündeki sayılar order_log ve execution_log CSV içeriğiyle uyumlu.
    Tam integration değil; sadece summary consistency testi.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    order_df = _make_order_df([
        {"ticker": "A", "signal_date": "2026-03-15", "intended_execution_date": "2026-03-16", "order_type": "MARKET_ON_NEXT_OPEN", "target_weight": 0.2, "ranking_score": 10.0, "order_status": "FILLED", "notes": ""},
        {"ticker": "B", "signal_date": "2026-03-15", "intended_execution_date": "2026-03-16", "order_type": "MARKET_ON_NEXT_OPEN", "target_weight": 0.2, "ranking_score": 9.0, "order_status": "FAILED_DATA", "notes": ""},
        {"ticker": "C", "signal_date": "2026-03-15", "intended_execution_date": "2026-03-16", "order_type": "MARKET_ON_NEXT_OPEN", "target_weight": 0.2, "ranking_score": 8.0, "order_status": "FAILED_DATA", "notes": ""},
    ])
    exec_df = _make_execution_df([
        {"ticker": "A", "signal_date": "2026-03-15", "intended_execution_date": "2026-03-16", "actual_execution_date": "2026-03-16", "execution_status": "FILLED", "fill_price": 100.0, "target_weight": 0.2, "ranking_score": 10.0, "execution_price_source": "next_day_Open", "notes": ""},
        {"ticker": "B", "signal_date": "2026-03-15", "intended_execution_date": "2026-03-16", "actual_execution_date": None, "execution_status": "FAILED_DATA", "fill_price": None, "target_weight": 0.2, "ranking_score": 9.0, "execution_price_source": "FAILED_DATA", "notes": ""},
        {"ticker": "C", "signal_date": "2026-03-15", "intended_execution_date": "2026-03-16", "actual_execution_date": None, "execution_status": "SKIPPED", "fill_price": None, "target_weight": 0.2, "ranking_score": 8.0, "execution_price_source": "", "notes": ""},
    ])

    _write_csv(state_dir / "order_log.csv", order_df)
    _write_csv(state_dir / "execution_log.csv", exec_df)
    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame(columns=["ticker", "signal_date", "ranking_score"]))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame(columns=["ticker", "decision", "reason"]))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]))
    _write_csv(state_dir / "daily_portfolio_snapshot.csv", pd.DataFrame(columns=["date", "equity"]))

    summary_row, _, _, order_read, exec_read = build_daily_summary(state_dir)

    assert summary_row["simulated_orders_count"] == len(order_read)
    assert summary_row["simulated_orders_count"] == 3

    filled_count = int((exec_read["execution_status"] == "FILLED").sum())
    failed_count = int((exec_read["execution_status"] != "FILLED").sum())
    assert summary_row["simulated_fills_count"] == filled_count
    assert summary_row["simulated_fills_count"] == 1
    assert summary_row["simulated_failed_count"] == failed_count
    assert summary_row["simulated_failed_count"] == 2


# -----------------------------------------------------------------------------
# 6) Phase 3.6: Guardrail BLOCK → execution'a girmez
# -----------------------------------------------------------------------------


def test_guardrail_blocked_candidate_does_not_reach_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Risk APPROVE olsa bile guardrail BLOCK ise aday execution_simulator'a girmez.
    portfolio_guardrail_checks.csv'de BLOCK yazılı olan ticker order/execution'da olmamalı.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    signals_df = _make_signals_df([
        {"ticker": "AAPL", "signal_date": "2026-03-13", "ranking_score": 10.0},
    ])
    risk_df = _make_risk_df([
        {"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "ranking_score": 10.0, "position_weight_assumed": 0.2},
    ])
    open_df = _make_open_positions_df([])
    trade_history_df = _make_trade_history_df()
    _write_minimal_state(state_dir, signals_df, risk_df, open_df, trade_history_df)
    _write_guardrail_checks(state_dir, [
        {
            "ticker": "AAPL",
            "signal_date": "2026-03-13",
            "guardrail_decision": "BLOCK",
            "guardrail_reason": "MAX_POSITIONS_REACHED",
            "projected_allocation": 20_000.0,
            "projected_position_weight": 0.2,
            "projected_gross_exposure_ratio": 0.2,
            "projected_utilization_ratio": 0.2,
            "projected_cash_ratio": 0.8,
        },
    ])

    def fake_fetch(tickers: List[str], period: str) -> Dict[str, pd.DataFrame]:
        return _make_fake_price_data("AAPL", "2026-03-13", "2026-03-14", open_price=100.0)

    import src.execution_simulator as es
    monkeypatch.setattr(es, "_fetch_price_data_for_tickers", fake_fetch)

    order_log, execution_log, _, _ = run_execution_simulation(state_dir, period="2mo")
    execution_write_outputs(state_dir, order_log, execution_log)

    assert order_log.empty
    assert execution_log.empty


# -----------------------------------------------------------------------------
# 7) Phase 3.6: Guardrail ALLOW + risk APPROVE → execution'a girer
# -----------------------------------------------------------------------------


def test_guardrail_allowed_candidate_reaches_execution_if_risk_approved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Guardrail ALLOW ve risk APPROVE ise aday execution_simulator'dan FILLED alabilir.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    signal_date = "2026-03-13"
    next_date = "2026-03-14"
    open_price = 175.50
    signals_df = _make_signals_df([
        {"ticker": "AAPL", "signal_date": signal_date, "ranking_score": 10.0},
    ])
    risk_df = _make_risk_df([
        {"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "ranking_score": 10.0, "position_weight_assumed": 0.2},
    ])
    open_df = _make_open_positions_df([])
    trade_history_df = _make_trade_history_df()
    _write_minimal_state(state_dir, signals_df, risk_df, open_df, trade_history_df)
    _write_guardrail_checks(state_dir, [
        {
            "ticker": "AAPL",
            "signal_date": signal_date,
            "guardrail_decision": "ALLOW",
            "guardrail_reason": "OK",
            "projected_allocation": 20_000.0,
            "projected_position_weight": 0.2,
            "projected_gross_exposure_ratio": 0.2,
            "projected_utilization_ratio": 0.2,
            "projected_cash_ratio": 0.8,
        },
    ])

    def fake_fetch(tickers: List[str], period: str) -> Dict[str, pd.DataFrame]:
        return _make_fake_price_data("AAPL", signal_date, next_date, open_price=open_price)

    import src.execution_simulator as es
    monkeypatch.setattr(es, "_fetch_price_data_for_tickers", fake_fetch)

    order_log, execution_log, _, _ = run_execution_simulation(state_dir, period="2mo")
    execution_write_outputs(state_dir, order_log, execution_log)

    assert not order_log.empty and "AAPL" in order_log["ticker"].tolist()
    assert not execution_log.empty
    aapl_exec = execution_log[execution_log["ticker"] == "AAPL"].iloc[0]
    assert aapl_exec["execution_status"] == "FILLED"


# -----------------------------------------------------------------------------
# 8) Phase 3.6: Summary guardrail sayıları
# -----------------------------------------------------------------------------


def test_summary_counts_guardrail_allowed_and_blocked(tmp_path: Path) -> None:
    """build_daily_summary guardrail_allowed_count ve guardrail_blocked_count döndürür."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame(columns=["ticker", "signal_date", "ranking_score"]))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame(columns=["ticker", "decision", "reason"]))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]))
    _write_csv(state_dir / "order_log.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(columns=["ticker", "execution_status"]))
    _write_guardrail_checks(state_dir, [
        {"ticker": "A", "signal_date": None, "guardrail_decision": "ALLOW", "guardrail_reason": "OK",
         "projected_allocation": 20_000.0, "projected_position_weight": 0.2, "projected_gross_exposure_ratio": 0.2, "projected_utilization_ratio": 0.2, "projected_cash_ratio": 0.8},
        {"ticker": "B", "signal_date": None, "guardrail_decision": "BLOCK", "guardrail_reason": "MAX_UTILIZATION_EXCEEDED",
         "projected_allocation": 20_000.0, "projected_position_weight": 0.2, "projected_gross_exposure_ratio": 0.2, "projected_utilization_ratio": 0.2, "projected_cash_ratio": 0.8},
    ])

    summary_row, _, _, _, _ = build_daily_summary(state_dir)

    assert summary_row.get("guardrail_allowed_count") == 1
    assert summary_row.get("guardrail_blocked_count") == 1
    assert isinstance(summary_row.get("guardrail_reason_breakdown"), dict)


# -----------------------------------------------------------------------------
# 9) Phase 3.6: Rapor Portfolio Guardrail bölümü
# -----------------------------------------------------------------------------


def test_report_contains_portfolio_guardrail_section(tmp_path: Path) -> None:
    """write_daily_pipeline_outputs ile üretilen rapor 'Portfolio Guardrail Summary' bölümünü içerir."""
    from src.daily_pipeline_runner import write_daily_pipeline_outputs

    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = state_dir / "reports" / "daily_pipeline_report.md"
    summary_row = {
        "effective_date": None,
        "total_signals": 0,
        "approved_signal_count": 0,
        "rejected_signal_count": 0,
        "simulated_orders_count": 0,
        "simulated_fills_count": 0,
        "simulated_failed_count": 0,
        "guardrail_allowed_count": 1,
        "guardrail_blocked_count": 0,
        "guardrail_reason_breakdown": None,
    }
    write_daily_pipeline_outputs(
        state_dir=state_dir,
        summary_row=summary_row,
        sig_df=pd.DataFrame(columns=["ticker"]),
        risk_df=pd.DataFrame(columns=["ticker", "decision"]),
        order_df=pd.DataFrame(columns=["ticker"]),
        exec_df=pd.DataFrame(columns=["ticker"]),
        output_report=report_path,
    )
    content = report_path.read_text(encoding="utf-8")
    assert "Portfolio Guardrail Summary" in content
    assert "ALLOW" in content or "guardrail" in content.lower()
