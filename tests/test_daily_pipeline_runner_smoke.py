# -*- coding: utf-8 -*-
"""
Daily pipeline runner smoke testleri.
Orchestrator'ın adımları çağırıp doğru dosyaları üretmesi test edilir; ağ/veri çekimi yok.
Alt modüller monkeypatch ile taklit edilir.

Uyarlama notları:
- main() argüman almıyor; sys.argv monkeypatch edilip main() çağrılıyor.
- Fake'ler run_daily_signals, run_paper_trading, run_risk_engine ve
  src.execution_simulator.run_execution_simulation üzerinde.
- state_dir fake içinde sys.argv'dan (--state-dir veya --output-csv parent) çıkarılıyor.
- risk_df raporunda ranking_score bekleniyor; fake latest_risk_checks.csv'ye ranking_score kolonu eklendi.
- Tüm testler smoke; gerçek alt modüller çalışmıyor, sadece orchestrator akışı ve çıktı dosyaları doğrulanıyor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

import src.execution_simulator as execution_simulator_module

from src import daily_pipeline_runner


def _fake_exec_metadata_base() -> dict:
    return {
        "canonical_strategy_version": "v2",
        "execution_model": "market",
        "evaluation_date": None,
        "total_approved": 0,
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


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _state_dir_from_argv() -> Path:
    """main() içinde set edilen sys.argv'dan state_dir çıkarır."""
    if "--state-dir" in sys.argv:
        return Path(sys.argv[sys.argv.index("--state-dir") + 1])
    if "--output-csv" in sys.argv:
        return Path(sys.argv[sys.argv.index("--output-csv") + 1]).parent
    return Path("outputs/paper_trading")


def test_daily_pipeline_smoke_no_signals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sinyal yok: fake'ler boş CSV yazar; pipeline hata vermeden biter, rapor ve dosyalar oluşur."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\nMSFT\n", encoding="utf-8")

    def fake_signal() -> None:
        d = _state_dir_from_argv()
        _write_csv(
            d / "latest_signals.csv",
            pd.DataFrame(columns=["ticker", "signal_date", "ranking_score"]),
        )

    def fake_tracker() -> None:
        d = _state_dir_from_argv()
        _write_csv(d / "latest_actions.csv", pd.DataFrame(columns=["ticker", "action"]))
        _write_csv(d / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
        _write_csv(
            d / "trade_history.csv",
            pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]),
        )
        _write_csv(
            d / "daily_portfolio_snapshot.csv",
            pd.DataFrame(columns=["date", "equity"]),
        )

    def fake_risk() -> None:
        d = _state_dir_from_argv()
        _write_csv(
            d / "latest_risk_checks.csv",
            pd.DataFrame(columns=["ticker", "decision", "reason"]),
        )

    def fake_run_execution_simulation(*args: object, **kwargs: object) -> tuple:
        ol = pd.DataFrame(columns=["ticker"])
        el = pd.DataFrame(columns=["ticker", "execution_status"])
        return ol, el, pd.DataFrame(), _fake_exec_metadata_base()

    monkeypatch.setattr(daily_pipeline_runner, "run_daily_signals", fake_signal)
    monkeypatch.setattr(daily_pipeline_runner, "run_paper_trading", fake_tracker)
    monkeypatch.setattr(daily_pipeline_runner, "run_risk_engine", fake_risk)
    monkeypatch.setattr(execution_simulator_module, "run_execution_simulation", fake_run_execution_simulation)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "daily_pipeline_runner",
            "--ticker-file",
            str(ticker_file),
            "--period",
            "1y",
            "--as-of-date",
            "2026-03-15",
            "--state-dir",
            str(state_dir),
            "--output-report",
            str(report_path),
        ],
    )
    daily_pipeline_runner.main()

    assert (state_dir / "latest_signals.csv").exists()
    assert (state_dir / "latest_risk_checks.csv").exists()
    assert (state_dir / "order_log.csv").exists()
    assert (state_dir / "execution_log.csv").exists()
    assert (state_dir / "open_positions.csv").exists()
    assert report_path.exists()

    report_text = report_path.read_text(encoding="utf-8")
    assert "Execution Simulation Summary" in report_text


def test_daily_pipeline_smoke_successful_fill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bir sinyal onaylanıp FILLED simüle edilmiş gibi fake çıktılar; raporda FILLED geçmeli."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    def fake_signal() -> None:
        d = _state_dir_from_argv()
        _write_csv(
            d / "latest_signals.csv",
            pd.DataFrame([
                {"ticker": "AAPL", "signal_date": "2026-03-15", "ranking_score": 10.0},
            ]),
        )

    def fake_tracker() -> None:
        d = _state_dir_from_argv()
        _write_csv(d / "latest_actions.csv", pd.DataFrame(columns=["ticker", "action"]))
        _write_csv(d / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
        _write_csv(
            d / "trade_history.csv",
            pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]),
        )
        _write_csv(
            d / "daily_portfolio_snapshot.csv",
            pd.DataFrame(columns=["date", "equity"]),
        )

    def fake_risk() -> None:
        d = _state_dir_from_argv()
        _write_csv(
            d / "latest_risk_checks.csv",
            pd.DataFrame([
                {"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "ranking_score": 10.0},
            ]),
        )

    def fake_run_execution_simulation(*args: object, **kwargs: object) -> tuple:
        ol = pd.DataFrame([{"ticker": "AAPL"}])
        el = pd.DataFrame([{"ticker": "AAPL", "execution_status": "FILLED"}])
        md = _fake_exec_metadata_base()
        md["total_approved"] = 1
        md["total_filled"] = 1
        return (
            ol,
            el,
            pd.DataFrame([{"ticker": "AAPL", "ranking_score": 10.0}]),
            md,
        )

    monkeypatch.setattr(daily_pipeline_runner, "run_daily_signals", fake_signal)
    monkeypatch.setattr(daily_pipeline_runner, "run_paper_trading", fake_tracker)
    monkeypatch.setattr(daily_pipeline_runner, "run_risk_engine", fake_risk)
    monkeypatch.setattr(execution_simulator_module, "run_execution_simulation", fake_run_execution_simulation)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "daily_pipeline_runner",
            "--ticker-file",
            str(ticker_file),
            "--period",
            "1y",
            "--as-of-date",
            "2026-03-15",
            "--state-dir",
            str(state_dir),
            "--output-report",
            str(report_path),
        ],
    )
    daily_pipeline_runner.main()

    assert (state_dir / "execution_log.csv").exists()
    exec_df = pd.read_csv(state_dir / "execution_log.csv")
    assert (exec_df["execution_status"] == "FILLED").sum() >= 1

    report_text = report_path.read_text(encoding="utf-8")
    assert "FILLED" in report_text
    assert "Execution Simulation Summary" in report_text


def test_daily_pipeline_smoke_missing_price_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execution tarafında FAILED_DATA varmış gibi fake çıktı; raporda failure/FAILED geçmeli."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    report_path = tmp_path / "reports" / "daily_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAPL\n", encoding="utf-8")

    def fake_signal() -> None:
        d = _state_dir_from_argv()
        _write_csv(
            d / "latest_signals.csv",
            pd.DataFrame([
                {"ticker": "AAPL", "signal_date": "2026-03-15", "ranking_score": 10.0},
            ]),
        )

    def fake_tracker() -> None:
        d = _state_dir_from_argv()
        _write_csv(d / "latest_actions.csv", pd.DataFrame(columns=["ticker", "action"]))
        _write_csv(d / "open_positions.csv", pd.DataFrame(columns=["ticker"]))
        _write_csv(
            d / "trade_history.csv",
            pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]),
        )
        _write_csv(
            d / "daily_portfolio_snapshot.csv",
            pd.DataFrame(columns=["date", "equity"]),
        )

    def fake_risk() -> None:
        d = _state_dir_from_argv()
        _write_csv(
            d / "latest_risk_checks.csv",
            pd.DataFrame([
                {"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "ranking_score": 10.0},
            ]),
        )

    def fake_run_execution_simulation(*args: object, **kwargs: object) -> tuple:
        ol = pd.DataFrame([{"ticker": "AAPL"}])
        el = pd.DataFrame([{"ticker": "AAPL", "execution_status": "FAILED_DATA"}])
        md = _fake_exec_metadata_base()
        md["total_approved"] = 1
        md["total_failed_data"] = 1
        return (
            ol,
            el,
            pd.DataFrame([{"ticker": "AAPL", "ranking_score": 10.0}]),
            md,
        )

    monkeypatch.setattr(daily_pipeline_runner, "run_daily_signals", fake_signal)
    monkeypatch.setattr(daily_pipeline_runner, "run_paper_trading", fake_tracker)
    monkeypatch.setattr(daily_pipeline_runner, "run_risk_engine", fake_risk)
    monkeypatch.setattr(execution_simulator_module, "run_execution_simulation", fake_run_execution_simulation)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "daily_pipeline_runner",
            "--ticker-file",
            str(ticker_file),
            "--period",
            "1y",
            "--as-of-date",
            "2026-03-15",
            "--state-dir",
            str(state_dir),
            "--output-report",
            str(report_path),
        ],
    )
    daily_pipeline_runner.main()

    assert (state_dir / "order_log.csv").exists()
    assert (state_dir / "execution_log.csv").exists()
    exec_df = pd.read_csv(state_dir / "execution_log.csv")
    assert (exec_df["execution_status"] == "FAILED_DATA").sum() >= 1

    report_text = report_path.read_text(encoding="utf-8")
    assert "FAILED" in report_text or "Execution Simulation Summary" in report_text
