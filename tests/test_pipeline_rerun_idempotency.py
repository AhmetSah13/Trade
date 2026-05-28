# -*- coding: utf-8 -*-
"""
Daily pipeline rerun / idempotency / reset-state davranış testleri.
Aynı koşullarda tekrar çalıştırmada duplicate, append bozulması ve determinism doğrulanır.

Mevcut davranış (inceleme sonucu):
- OVERWRITE: latest_signals.csv, latest_risk_checks.csv, open_positions.csv, trade_history.csv,
  order_log.csv, execution_log.csv, daily_pipeline_report.md (open("w") ile tam yeniden yazım)
- APPEND: daily_pipeline_summary.csv (concat existing + new row), daily_portfolio_snapshot.csv (tracker)

Kullanılan gerçek fonksiyonlar:
- daily_pipeline_runner.main, build_daily_summary
- test_reset_state: paper_trading_tracker.main gerçek çalışır (unlink); diğer adımlar fake kalır

Monkeypatch:
- run_daily_signals, run_paper_trading, run_risk_engine, execution_simulator.run_execution_simulation → fake
- test_reset_state: load_strategy_data boş döner; run_paper_trading gerçeğe geri alınır ki unlink yapılsın

Uyarlanan assertion’lar:
- Snapshot append olduğu için test_rerun_same_day_portfolio_snapshot_behaviour_is_expected: iki run sonrası satır sayısı +1 (kontrollü append).
- daily_pipeline_summary append olduğu için test_rerun_same_day_produces_stable_summary_metrics: build_daily_summary(state_dir) ile okunan metrikler karşılaştırılır (dosya satır sayısı değil).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

import src.execution_simulator as execution_simulator_module

from src import daily_pipeline_runner


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _state_dir_from_argv() -> Path:
    if "--state-dir" in sys.argv:
        return Path(sys.argv[sys.argv.index("--state-dir") + 1])
    if "--output-csv" in sys.argv:
        return Path(sys.argv[sys.argv.index("--output-csv") + 1]).parent
    return Path("outputs/paper_trading")


def _make_fake_signal_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "AAPL", "signal_date": "2026-03-15", "ranking_score": 10.0},
    ])


def _make_fake_risk_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "ranking_score": 10.0},
    ])


def _make_fake_order_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "AAPL", "signal_date": "2026-03-15", "intended_execution_date": "2026-03-16", "order_type": "MARKET_ON_NEXT_OPEN", "target_weight": 0.2, "ranking_score": 10.0, "order_status": "FILLED", "notes": ""},
    ])


def _make_fake_execution_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "AAPL", "signal_date": "2026-03-15", "intended_execution_date": "2026-03-16", "actual_execution_date": "2026-03-16", "execution_status": "FILLED", "fill_price": 175.5, "target_weight": 0.2, "ranking_score": 10.0, "execution_price_source": "next_day_Open", "notes": ""},
    ])


def _make_fake_open_positions_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "AAPL", "entry_date": "2026-03-15", "entry_price": 175.0},
    ])


def _make_fake_trade_history_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "MSFT", "entry_date": "2026-02-01", "exit_date": "2026-03-14"},
    ])


def _make_fake_snapshot_row() -> pd.DataFrame:
    return pd.DataFrame([{
        "date": "2026-03-15",
        "open_positions_count": 1,
        "total_closed_trades": 1,
        "total_open_positions": 1,
        "notes": "test",
    }])


def _install_fakes(monkeypatch: pytest.MonkeyPatch, state_dir: Path) -> None:
    def fake_signal() -> None:
        d = _state_dir_from_argv()
        _write_csv(d / "latest_signals.csv", _make_fake_signal_df())

    def fake_tracker() -> None:
        d = _state_dir_from_argv()
        _write_csv(d / "open_positions.csv", _make_fake_open_positions_df())
        _write_csv(d / "trade_history.csv", _make_fake_trade_history_df())
        _write_csv(d / "latest_actions.csv", pd.DataFrame(columns=["ticker", "action"]))
        snap = _make_fake_snapshot_row()
        snap_path = d / "daily_portfolio_snapshot.csv"
        if snap_path.exists():
            existing = _read_csv(snap_path)
            snap = pd.concat([existing, snap], ignore_index=True)
        _write_csv(snap_path, snap)

    def fake_risk() -> None:
        d = _state_dir_from_argv()
        _write_csv(d / "latest_risk_checks.csv", _make_fake_risk_df())

    def fake_run_execution_simulation(*args: object, **kwargs: object) -> tuple:
        ol = _make_fake_order_df()
        el = _make_fake_execution_df()
        md = {
            "canonical_strategy_version": "v2",
            "execution_model": "market",
            "evaluation_date": None,
            "total_approved": int(len(ol)),
            "total_filled": 0,
            "total_skipped": 0,
            "total_failed_data": 0,
            "total_failed_liquidity": 0,
            "total_partial_fill": 0,
            "simulated_commission_total": 0.0,
            "simulated_notional_total": 0.0,
            "notes": [],
            "capital_multiplier": 1.0,
        }
        return ol, el, pd.DataFrame(), md

    monkeypatch.setattr(daily_pipeline_runner, "run_daily_signals", fake_signal)
    monkeypatch.setattr(daily_pipeline_runner, "run_paper_trading", fake_tracker)
    monkeypatch.setattr(daily_pipeline_runner, "run_risk_engine", fake_risk)
    monkeypatch.setattr(execution_simulator_module, "run_execution_simulation", fake_run_execution_simulation)


def _run_pipeline(monkeypatch: pytest.MonkeyPatch, state_dir: Path, report_path: Path, ticker_file: Path, reset_state: bool = False) -> None:
    _install_fakes(monkeypatch, state_dir)
    argv = [
        "daily_pipeline_runner",
        "--ticker-file", str(ticker_file),
        "--period", "1y",
        "--as-of-date", "2026-03-15",
        "--state-dir", str(state_dir),
        "--output-report", str(report_path),
    ]
    if reset_state:
        argv.append("--reset-state")
    monkeypatch.setattr(sys, "argv", argv)
    daily_pipeline_runner.main()


def _normalize_df_for_compare(df: pd.DataFrame, sort_cols: list[str] | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    cols = [c for c in (sort_cols or []) if c in df.columns]
    if cols:
        df = df.sort_values(cols).reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# 1) Aynı gün iki run → summary metrikleri stabil
# -----------------------------------------------------------------------------


def test_rerun_same_day_produces_stable_summary_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    summary1, _, _, _, _ = daily_pipeline_runner.build_daily_summary(state_dir)

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    summary2, _, _, _, _ = daily_pipeline_runner.build_daily_summary(state_dir)

    assert summary1["total_signals"] == summary2["total_signals"]
    assert summary1["approved_signal_count"] == summary2["approved_signal_count"]
    assert summary1["rejected_signal_count"] == summary2["rejected_signal_count"]
    assert summary1["simulated_orders_count"] == summary2["simulated_orders_count"]
    assert summary1["simulated_fills_count"] == summary2["simulated_fills_count"]
    assert summary1["simulated_failed_count"] == summary2["simulated_failed_count"]
    assert summary1["open_positions_after"] == summary2["open_positions_after"]
    assert summary1["total_closed_trades"] == summary2["total_closed_trades"]


# -----------------------------------------------------------------------------
# 2) Rerun open_positions duplicate üretmemeli (overwrite)
# -----------------------------------------------------------------------------


def test_rerun_same_day_does_not_duplicate_open_positions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)

    open_df = _read_csv(state_dir / "open_positions.csv")
    if open_df.empty:
        return
    assert open_df["ticker"].tolist().count("AAPL") == 1
    assert len(open_df) == 1


# -----------------------------------------------------------------------------
# 3) Rerun trade_history kontrolsüz şişmemeli (overwrite)
# -----------------------------------------------------------------------------


def test_rerun_same_day_does_not_duplicate_trade_history_unexpectedly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    len1 = len(_read_csv(state_dir / "trade_history.csv"))
    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    hist_df = _read_csv(state_dir / "trade_history.csv")
    assert len(hist_df) == len1
    if not hist_df.empty and "ticker" in hist_df.columns and "entry_date" in hist_df.columns and "exit_date" in hist_df.columns:
        keys = hist_df["ticker"].astype(str) + hist_df["entry_date"].astype(str) + hist_df["exit_date"].astype(str)
        assert keys.nunique() == len(keys)


# -----------------------------------------------------------------------------
# 4) Report overwrite; append ile bozulmamalı
# -----------------------------------------------------------------------------


def test_rerun_same_day_report_is_overwritten_consistently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)

    report_text = report_path.read_text(encoding="utf-8")
    assert report_text.count("Execution Simulation Summary") == 1
    assert report_text.count("Daily Operational Summary") == 1
    assert report_text.count("## 2. Context") == 1


# -----------------------------------------------------------------------------
# 5) Order ve execution log rerun'da tutarlı (overwrite)
# -----------------------------------------------------------------------------


def test_rerun_same_day_order_and_execution_logs_remain_consistent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    order1 = _read_csv(state_dir / "order_log.csv")
    exec1 = _read_csv(state_dir / "execution_log.csv")
    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    order2 = _read_csv(state_dir / "order_log.csv")
    exec2 = _read_csv(state_dir / "execution_log.csv")

    assert len(order2) == len(order1)
    assert len(exec2) == len(exec1)
    if not exec2.empty and "ticker" in exec2.columns and "signal_date" in exec2.columns:
        dup = exec2.duplicated(subset=["ticker", "signal_date"])
        assert not dup.any(), "execution_log duplicate ticker/signal_date"


# -----------------------------------------------------------------------------
# 6) reset-state önceki state'i temizler
# -----------------------------------------------------------------------------


def test_reset_state_removes_previous_state_before_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    assert (state_dir / "open_positions.csv").exists()
    assert (state_dir / "latest_signals.csv").exists()

    import src.paper_trading_tracker as pt
    monkeypatch.setattr(pt, "load_strategy_data", lambda *args, **kwargs: {})
    _install_fakes(monkeypatch, state_dir)
    real_run_paper_trading = pt.main
    monkeypatch.setattr(daily_pipeline_runner, "run_paper_trading", real_run_paper_trading)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "daily_pipeline_runner",
            "--ticker-file", str(ticker_file),
            "--period", "1y",
            "--as-of-date", "2026-03-15",
            "--state-dir", str(state_dir),
            "--output-report", str(report_path),
            "--reset-state",
        ],
    )
    daily_pipeline_runner.main()

    assert not (state_dir / "open_positions.csv").exists()
    assert not (state_dir / "trade_history.csv").exists()
    assert not (state_dir / "daily_portfolio_snapshot.csv").exists()
    assert not (state_dir / "latest_signals.csv").exists()
    assert not (state_dir / "latest_actions.csv").exists()


# -----------------------------------------------------------------------------
# 7) Snapshot davranışı (append; iki run = iki satır)
# -----------------------------------------------------------------------------


def test_rerun_same_day_portfolio_snapshot_behaviour_is_expected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    snap1 = _read_csv(state_dir / "daily_portfolio_snapshot.csv")
    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    snap2 = _read_csv(state_dir / "daily_portfolio_snapshot.csv")

    assert (state_dir / "daily_portfolio_snapshot.csv").exists()
    assert "open_positions_count" in snap2.columns or snap2.empty
    assert "total_closed_trades" in snap2.columns or snap2.empty
    assert len(snap2) == len(snap1) + 1


# -----------------------------------------------------------------------------
# 8) Aynı input → aynı output (overwrite dosyalar)
# -----------------------------------------------------------------------------


def test_same_inputs_same_outputs_for_key_csvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    sig1 = _normalize_df_for_compare(_read_csv(state_dir / "latest_signals.csv"), ["ticker"])
    risk1 = _normalize_df_for_compare(_read_csv(state_dir / "latest_risk_checks.csv"), ["ticker"])
    order1 = _normalize_df_for_compare(_read_csv(state_dir / "order_log.csv"), ["ticker"])
    exec1 = _normalize_df_for_compare(_read_csv(state_dir / "execution_log.csv"), ["ticker"])
    open1 = _normalize_df_for_compare(_read_csv(state_dir / "open_positions.csv"), ["ticker"])
    hist1 = _normalize_df_for_compare(_read_csv(state_dir / "trade_history.csv"), ["ticker"])

    _run_pipeline(monkeypatch, state_dir, report_path, ticker_file)
    sig2 = _normalize_df_for_compare(_read_csv(state_dir / "latest_signals.csv"), ["ticker"])
    risk2 = _normalize_df_for_compare(_read_csv(state_dir / "latest_risk_checks.csv"), ["ticker"])
    order2 = _normalize_df_for_compare(_read_csv(state_dir / "order_log.csv"), ["ticker"])
    exec2 = _normalize_df_for_compare(_read_csv(state_dir / "execution_log.csv"), ["ticker"])
    open2 = _normalize_df_for_compare(_read_csv(state_dir / "open_positions.csv"), ["ticker"])
    hist2 = _normalize_df_for_compare(_read_csv(state_dir / "trade_history.csv"), ["ticker"])

    pd.testing.assert_frame_equal(sig1, sig2, check_dtype=False)
    pd.testing.assert_frame_equal(risk1, risk2, check_dtype=False)
    pd.testing.assert_frame_equal(order1, order2, check_dtype=False)
    pd.testing.assert_frame_equal(exec1, exec2, check_dtype=False)
    pd.testing.assert_frame_equal(open1, open2, check_dtype=False)
    pd.testing.assert_frame_equal(hist1, hist2, check_dtype=False)
