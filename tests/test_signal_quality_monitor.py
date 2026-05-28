# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path

from src.signal_quality_monitor import NA, write_signal_quality_report


def _write_csv(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join([header] + rows) + "\n"
    path.write_text(body, encoding="utf-8")


def _write_min_equity(state_dir: Path) -> None:
    _write_csv(
        state_dir / "daily_equity_curve.csv",
        "date,equity",
        ["2026-01-01,100000", "2026-01-02,100100"],
    )


def test_realized_return_varsa_metrikler_hesaplanir(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    _write_min_equity(state_dir)
    rows = [f"T{i},2026-01-01,2026-01-02,100,101,0.01,1,time_exit" for i in range(25)]
    _write_csv(
        state_dir / "trade_history.csv",
        "ticker,entry_date,exit_date,entry_price,exit_price,realized_return,holding_days,exit_reason",
        rows,
    )

    out_json = tmp_path / "signal_quality_report.json"
    write_signal_quality_report(state_dir=state_dir, json_path=out_json, md_path=tmp_path / "signal_quality_report.md")
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    metrics = payload["metrics"]

    assert metrics["rolling_win_rate_20"] != NA
    assert metrics["rolling_avg_trade_return_20"] != NA
    assert payload["return_source_used"] == "realized_return"
    assert payload["fallback_used"] is False


def test_sadece_return_pct_varsa_metrikler_hesaplanir(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    _write_min_equity(state_dir)
    rows = [f"T{i},2026-01-01,2026-01-02,100,102,0.02,1,time_exit" for i in range(25)]
    _write_csv(
        state_dir / "trade_history.csv",
        "ticker,entry_date,exit_date,entry_price,exit_price,return_pct,holding_days,exit_reason",
        rows,
    )

    out_json = tmp_path / "signal_quality_report.json"
    write_signal_quality_report(state_dir=state_dir, json_path=out_json, md_path=tmp_path / "signal_quality_report.md")
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    metrics = payload["metrics"]

    assert metrics["rolling_win_rate_20"] != NA
    assert payload["return_source_used"] == "return_pct"
    assert payload["fallback_used"] is False


def test_sadece_entry_exit_varsa_fallback_ile_hesaplanir(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    _write_min_equity(state_dir)
    rows = [f"T{i},2026-01-01,2026-01-02,100,101,1,time_exit" for i in range(25)]
    _write_csv(
        state_dir / "trade_history.csv",
        "ticker,entry_date,exit_date,entry_price,exit_price,holding_days,exit_reason",
        rows,
    )

    out_json = tmp_path / "signal_quality_report.json"
    write_signal_quality_report(state_dir=state_dir, json_path=out_json, md_path=tmp_path / "signal_quality_report.md")
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    metrics = payload["metrics"]

    assert metrics["rolling_win_rate_20"] != NA
    assert payload["return_source_used"] == "entry_exit_price"
    assert payload["fallback_used"] is True
    assert payload["return_count"] == 25
    assert payload["missing_return_count"] == 0


def test_getiri_kolonlari_yoksa_not_available_ve_missing_reason(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    _write_min_equity(state_dir)
    rows = [f"T{i},2026-01-01,1,time_exit" for i in range(5)]
    _write_csv(
        state_dir / "trade_history.csv",
        "ticker,entry_date,holding_days,exit_reason",
        rows,
    )

    out_json = tmp_path / "signal_quality_report.json"
    write_signal_quality_report(state_dir=state_dir, json_path=out_json, md_path=tmp_path / "signal_quality_report.md")
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    metrics = payload["metrics"]

    assert metrics["rolling_win_rate_20"] == NA
    missing_inputs = metrics["missing_inputs"]
    assert any("realized_return/return_pct yok" in m for m in missing_inputs)
    assert payload["return_count"] == 0


def test_metadata_icinde_trade_history_yolu_ve_kolonlar_var(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    _write_min_equity(state_dir)
    _write_csv(
        state_dir / "trade_history.csv",
        "ticker,entry_date,exit_date,entry_price,exit_price,realized_return",
        ["AAPL,2026-01-01,2026-01-02,100,101,0.01"],
    )

    out_json = tmp_path / "signal_quality_report.json"
    write_signal_quality_report(state_dir=state_dir, json_path=out_json, md_path=tmp_path / "signal_quality_report.md")
    payload = json.loads(out_json.read_text(encoding="utf-8"))

    assert payload["state_dir"] == str(state_dir)
    assert payload["input_trade_history_path"] == str(state_dir / "trade_history.csv")
    assert "realized_return" in payload["input_trade_history_columns"]
    assert "return_sources_used" in payload
