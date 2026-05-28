# -*- coding: utf-8 -*-
"""
Execution simulator yardımcı fonksiyonları için unit testler.
Ağ çağrısı yok; sadece resolve_next_execution_date, lookup_execution_price, get_approved_signals.

Uyarlama notları:
- Import: src.execution_simulator (proje kökünden çalıştırıldığında src.*).
- lookup_execution_price: DataFrame tarihin index'te olması bekleniyor; source "next_day_Open" / "next_day_Close".
- get_approved_signals: risk_df'te decision, open_df'te ticker, sig_df'te ticker + signal_date + ranking_score;
  eşleşmeyen APPROVE için match_notes ile FAILED_DATA satırı dönüyor.
- Tüm testler pure unit; fixture/DataFrame test içinde oluşturuluyor.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.execution_simulator import (
    STATUS_FAILED_DATA,
    STATUS_FILLED,
    STATUS_PENDING_NEXT_BAR,
    classify_next_bar_availability,
    compute_commission_cost,
    compute_slippage_adjusted_price,
    evaluate_liquidity,
    get_approved_signals,
    lookup_execution_price,
    resolve_next_execution_date,
    run_execution_simulation,
    write_outputs,
)


def test_resolve_next_execution_date_returns_next_trading_day() -> None:
    trading_dates = pd.DatetimeIndex(
        pd.to_datetime(["2026-03-13", "2026-03-16", "2026-03-17"])
    )
    signal_date = pd.Timestamp("2026-03-15")
    result = resolve_next_execution_date(signal_date, trading_dates)
    assert result is not None
    assert pd.Timestamp(result) == pd.Timestamp("2026-03-16")


def test_resolve_next_execution_date_returns_none_when_no_later_date() -> None:
    trading_dates = pd.DatetimeIndex(pd.to_datetime(["2026-03-13", "2026-03-14"]))
    signal_date = pd.Timestamp("2026-03-15")
    result = resolve_next_execution_date(signal_date, trading_dates)
    assert result is None


def test_resolve_next_execution_date_returns_none_for_none_signal_date() -> None:
    trading_dates = pd.DatetimeIndex(pd.to_datetime(["2026-03-16"]))
    result = resolve_next_execution_date(None, trading_dates)
    assert result is None


def test_classify_next_bar_availability_returns_pending_when_signal_date_is_last_bar() -> None:
    df = pd.DataFrame(
        {"Open": [100.0], "Close": [101.0], "Volume": [10000]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-03-16"])),
    )
    status, msg, intended = classify_next_bar_availability(
        ticker="AAPL",
        signal_date=pd.Timestamp("2026-03-16"),
        data_by_ticker={"AAPL": df},
    )
    assert status == "pending_next_bar"
    assert "sonraki" in msg.lower() or "bar" in msg.lower()
    assert intended is None


def test_lookup_execution_price_prefers_open() -> None:
    """Fiyat DataFrame'de tarih index'te olmalı; Open tercih edilir."""
    df = pd.DataFrame(
        {"Open": [101.5], "Close": [102.0]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-03-16"])),
    )
    data_by_ticker: dict[str, pd.DataFrame] = {"AAPL": df}
    price, source = lookup_execution_price(
        "AAPL", pd.Timestamp("2026-03-16"), data_by_ticker
    )
    assert price == 101.5
    assert source == "next_day_Open"


def test_lookup_execution_price_falls_back_to_close() -> None:
    """Open yoksa veya NaN ise Close kullanılır."""
    df = pd.DataFrame(
        {"Open": [float("nan")], "Close": [102.0]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-03-16"])),
    )
    data_by_ticker: dict[str, pd.DataFrame] = {"AAPL": df}
    price, source = lookup_execution_price(
        "AAPL", pd.Timestamp("2026-03-16"), data_by_ticker
    )
    assert price == 102.0
    assert source == "next_day_Close"


def test_lookup_execution_price_returns_failed_data_when_missing() -> None:
    """Open ve Close yoksa veya NaN ise (None, 'FAILED_DATA') döner."""
    df = pd.DataFrame(
        {"Open": [float("nan")], "Close": [float("nan")]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-03-16"])),
    )
    data_by_ticker: dict[str, pd.DataFrame] = {"AAPL": df}
    price, source = lookup_execution_price(
        "AAPL", pd.Timestamp("2026-03-16"), data_by_ticker
    )
    assert price is None
    assert source == "FAILED_DATA"


def test_lookup_execution_price_returns_failed_data_when_ticker_missing() -> None:
    data_by_ticker: dict[str, pd.DataFrame] = {}
    price, source = lookup_execution_price(
        "UNKNOWN", pd.Timestamp("2026-03-16"), data_by_ticker
    )
    assert price is None
    assert source == "FAILED_DATA"


def test_lookup_execution_price_returns_failed_data_when_date_not_in_index() -> None:
    df = pd.DataFrame(
        {"Open": [101.0], "Close": [102.0]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-03-17"])),
    )
    data_by_ticker: dict[str, pd.DataFrame] = {"AAPL": df}
    price, source = lookup_execution_price(
        "AAPL", pd.Timestamp("2026-03-16"), data_by_ticker
    )
    assert price is None
    assert source == "FAILED_DATA"


def test_get_approved_signals_excludes_open_positions() -> None:
    """decision==APPROVE olanlar alınır; open_positions'taki ticker'lar hariç tutulur."""
    risk_df = pd.DataFrame(
        {
            "ticker": ["AAPL", "MSFT", "NVDA"],
            "decision": ["APPROVE", "APPROVE", "REJECT"],
            "ranking_score": [10.0, 9.0, 8.0],
            "position_weight_assumed": [0.2, 0.2, 0.2],
        }
    )
    open_df = pd.DataFrame({"ticker": ["MSFT"]})
    sig_df = pd.DataFrame(
        {
            "ticker": ["AAPL", "MSFT", "NVDA"],
            "signal_date": ["2026-03-15", "2026-03-15", "2026-03-15"],
            "ranking_score": [10.0, 9.0, 8.0],
        }
    )
    approved = get_approved_signals(risk_df, open_df, sig_df)
    assert not approved.empty
    tickers = set(approved["ticker"].tolist())
    assert "AAPL" in tickers
    assert "MSFT" not in tickers
    assert "NVDA" not in tickers


def test_get_approved_signals_includes_match_notes_when_signal_missing() -> None:
    """Onaylı ticker latest_signals'da yoksa satır match_notes ile FAILED_DATA notu alır."""
    risk_df = pd.DataFrame(
        {
            "ticker": ["AAPL", "XYZ"],
            "decision": ["APPROVE", "APPROVE"],
            "ranking_score": [10.0, 5.0],
            "position_weight_assumed": [0.2, 0.2],
        }
    )
    open_df = pd.DataFrame(columns=["ticker"])
    sig_df = pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "signal_date": ["2026-03-15"],
            "ranking_score": [10.0],
        }
    )
    approved = get_approved_signals(risk_df, open_df, sig_df)
    assert len(approved) == 2
    aapl = approved[approved["ticker"] == "AAPL"].iloc[0]
    xyz = approved[approved["ticker"] == "XYZ"].iloc[0]
    assert pd.isna(aapl.get("match_notes")) or aapl.get("match_notes") is None
    assert "FAILED_DATA" in str(xyz.get("match_notes", ""))


def test_get_approved_signals_empty_when_no_approve() -> None:
    risk_df = pd.DataFrame(
        {"ticker": ["AAPL"], "decision": ["REJECT"], "ranking_score": [10.0]}
    )
    open_df = pd.DataFrame(columns=["ticker"])
    sig_df = pd.DataFrame(
        {"ticker": ["AAPL"], "signal_date": ["2026-03-15"], "ranking_score": [10.0]}
    )
    approved = get_approved_signals(risk_df, open_df, sig_df)
    assert approved.empty


def test_get_approved_signals_empty_when_risk_empty() -> None:
    risk_df = pd.DataFrame(columns=["ticker", "decision"])
    open_df = pd.DataFrame(columns=["ticker"])
    sig_df = pd.DataFrame(columns=["ticker", "signal_date", "ranking_score"])
    approved = get_approved_signals(risk_df, open_df, sig_df)
    assert approved.empty


# -----------------------------------------------------------------------------
# Phase 6: Execution realism helpers
# -----------------------------------------------------------------------------


def test_compute_commission_cost_fixed_only() -> None:
    assert compute_commission_cost(10_000.0, commission_fixed=5.0, commission_bps=0) == 5.0
    assert compute_commission_cost(0, commission_fixed=5.0) == 0.0


def test_compute_commission_cost_bps_only() -> None:
    assert compute_commission_cost(100_000.0, commission_fixed=0, commission_bps=10) == 100.0
    assert compute_commission_cost(50_000.0, commission_bps=5) == 25.0


def test_compute_commission_cost_fixed_plus_bps() -> None:
    assert compute_commission_cost(
        100_000.0, commission_fixed=1.0, commission_bps=5
    ) == 1.0 + 50.0


def test_compute_slippage_adjusted_price_buy() -> None:
    assert compute_slippage_adjusted_price(100.0, 10, side="buy") == 100.1
    assert compute_slippage_adjusted_price(100.0, 0, side="buy") == 100.0
    assert compute_slippage_adjusted_price(100.0, 100, side="buy") == 101.0


def test_liquidity_check_allows_when_under_limit() -> None:
    status, allowed, note = evaluate_liquidity(100.0, 10_000.0, 0.1, "fail")
    assert status == "ok"
    assert allowed == 100.0
    assert note == ""


def test_liquidity_check_fails_when_over_limit() -> None:
    status, allowed, note = evaluate_liquidity(2_000.0, 10_000.0, 0.1, "fail")
    assert status == "FAILED_LIQUIDITY"
    assert allowed == 0.0
    assert "participation" in note or note


def test_liquidity_check_partial_fill_if_policy_partial() -> None:
    status, allowed, note = evaluate_liquidity(2_000.0, 10_000.0, 0.1, "partial")
    assert status == "PARTIAL_FILL"
    assert allowed == 1000.0


def test_run_execution_simulation_marks_pending_when_signal_date_is_last_available_bar(monkeypatch, tmp_path) -> None:
    state_dir = tmp_path
    approved = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": pd.Timestamp("2026-03-16"),
                "ranking_score": 10.0,
                "position_weight_assumed": 0.2,
                "strategy_name": "breakout",
            }
        ]
    )
    df = pd.DataFrame(
        {"Open": [101.0], "Close": [102.0], "Volume": [10000]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-03-16"])),
    )

    monkeypatch.setattr(
        "src.execution_simulator.load_execution_inputs",
        lambda _state_dir: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
    )
    monkeypatch.setattr(
        "src.execution_simulator._fetch_price_data_for_tickers",
        lambda tickers, period, universe="nasdaq100": {"AAPL": df},
    )

    order_log, execution_log, approved_df, metadata = run_execution_simulation(
        state_dir=state_dir,
        approved_override=approved,
    )

    assert approved_df.iloc[0]["execution_status"] == STATUS_PENDING_NEXT_BAR
    assert approved_df.iloc[0]["order_status"] == STATUS_PENDING_NEXT_BAR
    assert execution_log.iloc[0]["execution_status"] == STATUS_PENDING_NEXT_BAR
    assert order_log.iloc[0]["order_status"] == STATUS_PENDING_NEXT_BAR
    assert metadata["total_pending_next_bar"] == 1
    assert metadata["total_failed_data"] == 0


def test_run_execution_simulation_keeps_failed_data_when_market_data_missing(monkeypatch, tmp_path) -> None:
    state_dir = tmp_path
    approved = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": pd.Timestamp("2026-03-16"),
                "ranking_score": 10.0,
                "position_weight_assumed": 0.2,
                "strategy_name": "breakout",
            }
        ]
    )

    monkeypatch.setattr(
        "src.execution_simulator.load_execution_inputs",
        lambda _state_dir: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
    )
    monkeypatch.setattr(
        "src.execution_simulator._fetch_price_data_for_tickers",
        lambda tickers, period, universe="nasdaq100": {},
    )

    _order_log, execution_log, approved_df, metadata = run_execution_simulation(
        state_dir=state_dir,
        approved_override=approved,
    )

    assert approved_df.iloc[0]["execution_status"] == STATUS_FAILED_DATA
    assert execution_log.iloc[0]["execution_status"] == STATUS_FAILED_DATA
    assert metadata["total_failed_data"] == 1


def test_run_execution_simulation_keeps_normal_fill_when_next_bar_exists(monkeypatch, tmp_path) -> None:
    state_dir = tmp_path
    approved = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": pd.Timestamp("2026-03-16"),
                "ranking_score": 10.0,
                "position_weight_assumed": 0.2,
                "strategy_name": "breakout",
            }
        ]
    )
    df = pd.DataFrame(
        {"Open": [101.0, 103.0], "Close": [102.0, 104.0], "Volume": [10000, 12000]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-03-16", "2026-03-17"])),
    )

    monkeypatch.setattr(
        "src.execution_simulator.load_execution_inputs",
        lambda _state_dir: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
    )
    monkeypatch.setattr(
        "src.execution_simulator._fetch_price_data_for_tickers",
        lambda tickers, period, universe="nasdaq100": {"AAPL": df},
    )

    _order_log, execution_log, approved_df, metadata = run_execution_simulation(
        state_dir=state_dir,
        approved_override=approved,
    )

    assert approved_df.iloc[0]["execution_status"] == STATUS_FILLED
    assert execution_log.iloc[0]["execution_status"] == STATUS_FILLED
    assert pd.Timestamp(approved_df.iloc[0]["actual_execution_date"]) == pd.Timestamp("2026-03-17")
    assert metadata["total_pending_next_bar"] == 0


def test_write_outputs_persists_pending_status_clearly(monkeypatch, tmp_path) -> None:
    state_dir = tmp_path
    approved = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": pd.Timestamp("2026-03-16"),
                "ranking_score": 10.0,
                "position_weight_assumed": 0.2,
                "strategy_name": "breakout",
            }
        ]
    )
    df = pd.DataFrame(
        {"Open": [101.0], "Close": [102.0], "Volume": [10000]},
        index=pd.DatetimeIndex(pd.to_datetime(["2026-03-16"])),
    )

    monkeypatch.setattr(
        "src.execution_simulator.load_execution_inputs",
        lambda _state_dir: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
    )
    monkeypatch.setattr(
        "src.execution_simulator._fetch_price_data_for_tickers",
        lambda tickers, period, universe="nasdaq100": {"AAPL": df},
    )

    order_log, execution_log, _approved_df, _metadata = run_execution_simulation(
        state_dir=state_dir,
        approved_override=approved,
    )
    write_outputs(state_dir, order_log, execution_log)

    order_written = pd.read_csv(state_dir / "order_log.csv")
    exec_written = pd.read_csv(state_dir / "execution_log.csv")
    assert order_written.iloc[0]["order_status"] == STATUS_PENDING_NEXT_BAR
    assert exec_written.iloc[0]["execution_status"] == STATUS_PENDING_NEXT_BAR
    assert STATUS_PENDING_NEXT_BAR in str(order_written.iloc[0]["notes"]) or "bar" in str(order_written.iloc[0]["notes"]).lower()
    assert STATUS_PENDING_NEXT_BAR in str(exec_written.iloc[0]["execution_price_source"]) or STATUS_PENDING_NEXT_BAR in str(exec_written.iloc[0]["execution_status"])
