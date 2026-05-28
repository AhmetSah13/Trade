from __future__ import annotations

import math
from datetime import date

import pandas as pd
import pytest

from src.paper_trading_monitor import (
    PaperMonitorConfig,
    compute_tracker_performance_metrics,
    _update_equity_tracker_mark_to_market,
    summarize_paper_trading_state,
    generate_daily_paper_trading_report,
)


def test_equity_tracker_mark_to_market_adds_daily_row(monkeypatch, tmp_path):
    state_dir = tmp_path
    portfolio_path = state_dir / "portfolio_state.csv"
    portfolio_df = pd.DataFrame(
        [
            {"ticker": "AAA", "entry_price": 100.0, "entry_date": "2026-03-20", "holding_days": 1},
            {"ticker": "BBB", "entry_price": 50.0, "entry_date": "2026-03-20", "holding_days": 1},
        ]
    )
    portfolio_df.to_csv(portfolio_path, index=False)

    cfg = PaperMonitorConfig()
    tracker_path = state_dir / cfg.paper_equity_tracker_csv
    pd.DataFrame(
        [
            {"date": "2026-03-20", "portfolio_value": 1.0, "spy_value": 1.0},
        ]
    ).to_csv(tracker_path, index=False)

    def fake_fetch_close_series_for_range(ticker: str, _start: date, _end: date):
        if ticker == "AAA":
            return {_end: 110.0}
        if ticker == "BBB":
            return {_end: 45.0}
        if ticker == "SPY":
            return {_end: 500.0}
        return {}

    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_series_for_range", fake_fetch_close_series_for_range)
    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_for_date", lambda _t, _d: 500.0)
    monkeypatch.setattr("src.paper_trading_monitor._load_position_params", lambda: (100_000.0, 5))

    _update_equity_tracker_mark_to_market(state_dir, cfg, run_day=date(2026, 3, 24))

    out_df = pd.read_csv(tracker_path)
    assert len(out_df) == 2
    last = out_df.iloc[-1]
    assert str(last["date"]) == "2026-03-24"
    assert float(last["portfolio_value"]) > 0
    assert float(last["spy_value"]) > 0


def test_daily_monitor_summary_latest_equity_not_null(monkeypatch, tmp_path):
    state_dir = tmp_path
    cfg = PaperMonitorConfig()

    pd.DataFrame(
        [
            {"ticker": "AAA", "entry_price": 100.0, "entry_date": "2026-03-20", "holding_days": 1},
        ]
    ).to_csv(state_dir / cfg.portfolio_state_csv, index=False)
    pd.DataFrame(
        [
            {"date": "2026-03-20", "portfolio_value": 1.0, "spy_value": 1.0},
        ]
    ).to_csv(state_dir / cfg.paper_equity_tracker_csv, index=False)

    def fake_fetch_close_series_for_range(ticker: str, _start: date, _end: date):
        if ticker == "AAA":
            return {_end: 120.0}
        if ticker == "SPY":
            return {_end: 500.0}
        return {}

    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_series_for_range", fake_fetch_close_series_for_range)
    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_for_date", lambda _t, _d: 500.0)
    monkeypatch.setattr("src.paper_trading_monitor._load_position_params", lambda: (100_000.0, 5))

    summary = generate_daily_paper_trading_report(state_dir, cfg)
    latest_equity = summary["portfolio_state"]["latest_equity"]
    assert latest_equity is not None
    assert float(latest_equity) > 0


def test_daily_monitor_summary_current_drawdown_in_valid_range(monkeypatch, tmp_path):
    state_dir = tmp_path
    cfg = PaperMonitorConfig()

    pd.DataFrame(
        [
            {"ticker": "AAA", "entry_price": 100.0, "entry_date": "2026-03-20", "holding_days": 1},
        ]
    ).to_csv(state_dir / cfg.portfolio_state_csv, index=False)
    pd.DataFrame(
        [
            {"date": "2026-03-20", "portfolio_value": 1.0, "spy_value": 1.0},
            {"date": "2026-03-21", "portfolio_value": 1.1, "spy_value": 1.01},
        ]
    ).to_csv(state_dir / cfg.paper_equity_tracker_csv, index=False)

    def fake_fetch_close_series_for_range(ticker: str, _start: date, _end: date):
        if ticker == "AAA":
            return {_end: 90.0}  # entry 100 -> düşüş, drawdown üretir
        if ticker == "SPY":
            return {_end: 500.0}
        return {}

    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_series_for_range", fake_fetch_close_series_for_range)
    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_for_date", lambda _t, _d: 500.0)
    monkeypatch.setattr("src.paper_trading_monitor._load_position_params", lambda: (100_000.0, 5))

    summary = generate_daily_paper_trading_report(state_dir, cfg)
    dd = summary["portfolio_state"]["current_drawdown"]
    assert dd is not None
    assert -1.0 <= float(dd) <= 0.0


def test_equity_tracker_backfills_missing_market_days(monkeypatch, tmp_path):
    state_dir = tmp_path
    cfg = PaperMonitorConfig()

    pd.DataFrame(
        [
            {"ticker": "MU", "entry_price": 100.0, "entry_date": "2026-03-16", "holding_days": 4},
        ]
    ).to_csv(state_dir / cfg.portfolio_state_csv, index=False)

    pd.DataFrame(
        [
            {"date": "2026-03-16", "portfolio_value": 1.0, "spy_value": 1.0},
            {"date": "2026-03-18", "portfolio_value": 1.01, "spy_value": 1.01},
        ]
    ).to_csv(state_dir / cfg.paper_equity_tracker_csv, index=False)

    def fake_fetch_close_series_for_range(ticker: str, start: date, end: date):
        if ticker == "SPY":
            # Açık günler: 19,20,21,24 (senaryo doğrulaması)
            return {
                date(2026, 3, 19): 500.0,
                date(2026, 3, 20): 502.0,
                date(2026, 3, 21): 501.0,
                date(2026, 3, 24): 503.0,
            }
        if ticker == "MU":
            return {
                date(2026, 3, 19): 101.0,
                date(2026, 3, 20): 102.0,
                date(2026, 3, 21): 100.5,
                date(2026, 3, 24): 103.0,
            }
        return {}

    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_series_for_range", fake_fetch_close_series_for_range)
    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_for_date", lambda _t, _d: 500.0)
    monkeypatch.setattr("src.paper_trading_monitor._load_position_params", lambda: (100_000.0, 5))

    _update_equity_tracker_mark_to_market(state_dir, cfg, run_day=date(2026, 3, 24))

    out_df = pd.read_csv(state_dir / cfg.paper_equity_tracker_csv)
    got_dates = out_df["date"].astype(str).tolist()
    for d in ["2026-03-16", "2026-03-18", "2026-03-19", "2026-03-20", "2026-03-21", "2026-03-24"]:
        assert d in got_dates


def test_tracker_performance_metrics_expected_values():
    """Normalize tracker: son/ilk - 1 formülü; NaN üretilmez."""
    df = pd.DataFrame(
        [
            {"date": "2026-03-16", "portfolio_value": 1.0, "spy_value": 1.0},
            {"date": "2026-03-23", "portfolio_value": 0.983047, "spy_value": 0.982273},
        ]
    )
    m = compute_tracker_performance_metrics(df)
    assert not math.isnan(m["cumulative_return"])
    assert not math.isnan(m["benchmark_return"])
    assert not math.isnan(m["alpha"])
    assert abs(m["cumulative_return"] - (0.983047 / 1.0 - 1.0)) < 1e-9
    assert abs(m["benchmark_return"] - (0.982273 / 1.0 - 1.0)) < 1e-9
    assert abs(m["alpha"] - (m["cumulative_return"] - m["benchmark_return"])) < 1e-12


def test_tracker_performance_metrics_skips_incomplete_last_row():
    """Son satır eksik (NaN) ise kümülatif getiri bir önceki tam güne göre hesaplanır; NaN dönmez."""
    df = pd.DataFrame(
        [
            {"date": "2026-03-16", "portfolio_value": 1.0, "spy_value": 1.0},
            {"date": "2026-03-20", "portfolio_value": 0.99, "spy_value": 0.98},
            {"date": "2026-03-24", "portfolio_value": float("nan"), "spy_value": float("nan")},
        ]
    )
    m = compute_tracker_performance_metrics(df)
    assert m["cumulative_return"] == pytest.approx(0.99 / 1.0 - 1.0)
    assert m["benchmark_return"] == pytest.approx(0.98 / 1.0 - 1.0)
    assert not math.isnan(m["alpha"])


def test_monitor_falls_back_to_latest_signals_when_signals_today_header_only(tmp_path):
    state_dir = tmp_path
    cfg = PaperMonitorConfig()

    # signals_today: sadece header, satır yok (boş/stale)
    pd.DataFrame(columns=["date", "ticker"]).to_csv(state_dir / cfg.signals_today_csv, index=False)

    # latest_signals: 6 satırlık güncel sinyaller
    latest_df = pd.DataFrame(
        [
            {"date": "2026-04-25", "ticker": f"T{i}"} for i in range(6)
        ]
    )
    latest_df.to_csv(state_dir / "latest_signals.csv", index=False)

    summary = summarize_paper_trading_state(state_dir, cfg)
    funnel = summary["signal_funnel"]

    assert funnel["raw_signals"] == 6
    assert summary["signal_source"] == "latest_signals_fallback"
    warnings = summary["operational_warnings"]
    assert any("signal_source_fallback:latest_signals_fallback" in w for w in warnings)


def test_daily_monitor_report_includes_returns_no_nan(monkeypatch, tmp_path):
    state_dir = tmp_path
    cfg = PaperMonitorConfig()
    pd.DataFrame(
        [
            {"ticker": "AAA", "entry_price": 100.0, "entry_date": "2026-03-20", "holding_days": 1},
        ]
    ).to_csv(state_dir / cfg.portfolio_state_csv, index=False)
    pd.DataFrame(
        [
            {"date": "2026-03-16", "portfolio_value": 1.0, "spy_value": 1.0},
            {"date": "2026-03-23", "portfolio_value": 0.983047, "spy_value": 0.982273},
        ]
    ).to_csv(state_dir / cfg.paper_equity_tracker_csv, index=False)

    def fake_fetch_close_series_for_range(ticker: str, _start: date, _end: date):
        if ticker == "AAA":
            return {_end: 120.0}
        if ticker == "SPY":
            return {_end: 500.0}
        return {}

    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_series_for_range", fake_fetch_close_series_for_range)
    monkeypatch.setattr("src.paper_trading_monitor._fetch_close_for_date", lambda _t, _d: 500.0)
    monkeypatch.setattr("src.paper_trading_monitor._load_position_params", lambda: (100_000.0, 5))
    monkeypatch.setattr("src.paper_trading_monitor._update_equity_tracker_mark_to_market", lambda *a, **k: None)

    summary = generate_daily_paper_trading_report(state_dir, cfg)
    for key in ("cumulative_return", "benchmark_return", "alpha"):
        assert key in summary
        assert not math.isnan(float(summary[key]))
        assert isinstance(summary[key], (float, int))


def test_monitor_prefers_signals_today_when_current_and_non_empty(tmp_path):
    state_dir = tmp_path
    cfg = PaperMonitorConfig()

    # Bugüne ait 3 satırlık signals_today
    today_df = pd.DataFrame(
        [
            {"date": "2026-04-25", "ticker": "AAA"},
            {"date": "2026-04-25", "ticker": "BBB"},
            {"date": "2026-04-25", "ticker": "CCC"},
        ]
    )
    today_df.to_csv(state_dir / cfg.signals_today_csv, index=False)

    # latest_signals da var ama aynı tarih (veya aynı içerik)
    today_df.to_csv(state_dir / "latest_signals.csv", index=False)

    summary = summarize_paper_trading_state(state_dir, cfg)
    funnel = summary["signal_funnel"]

    assert funnel["raw_signals"] == 3
    assert summary["signal_source"] == "signals_today"
    warnings = summary["operational_warnings"]
    assert not any("signal_source_fallback" in w for w in warnings)


def test_monitor_reports_zero_signals_when_both_sources_empty(tmp_path):
    state_dir = tmp_path
    cfg = PaperMonitorConfig()

    # signals_today ve latest_signals yok / boş
    # (hiç dosya oluşturmuyoruz)

    summary = summarize_paper_trading_state(state_dir, cfg)
    funnel = summary["signal_funnel"]

    assert funnel["raw_signals"] == 0
    assert summary["signal_source"] == "signals_today"
