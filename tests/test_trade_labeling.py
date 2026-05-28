# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.daily_signal_generator import write_daily_signal_report
from src.paper_trading_pipeline import _signals_to_today_format


def test_daily_signal_report_entry_date_next_business_day(tmp_path: Path) -> None:
    out = tmp_path / "daily_signal_report.csv"
    as_of = pd.Timestamp("2026-03-24")  # Salı
    write_daily_signal_report(
        signals=[{"ticker": "AAPL", "ranking_score": 1.23}],
        as_of_date=as_of,
        output_path=out,
        strategy_name="test",
        params={"strategy_mode": "breakout_volume_momentum_exit"},
        current_regime="bullish",
    )
    df = pd.read_csv(out)
    assert not df.empty
    assert str(df.iloc[0]["date"]) == "2026-03-24"
    assert str(df.iloc[0]["entry_date"]) == "2026-03-25"
    assert str(df.iloc[0]["entry_date"]) != str(df.iloc[0]["date"])


def test_signals_to_today_format_uses_t_plus_1_open() -> None:
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-03-24"),
            pd.Timestamp("2026-03-25"),
        ]
    )
    df = pd.DataFrame(
        {
            "Open": [100.0, 105.0],
            "Close": [101.0, 106.0],
        },
        index=idx,
    )
    rows = _signals_to_today_format(
        signals=[{"ticker": "AAPL", "ranking_score": 2.0}],
        data_with_filters={"AAPL": df},
        signal_date=pd.Timestamp("2026-03-24"),
        allocation_by_ticker={},
    )
    assert len(rows) == 1
    r = rows[0]
    assert r["signal_date"] == "2026-03-24"
    assert r["entry_execution_date"] == "2026-03-25"
    assert float(r["entry_price"]) == 105.0
