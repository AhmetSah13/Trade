# -*- coding: utf-8 -*-
"""Walk-forward strict yardımcıları (hafif)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.portfolio_construction import run_portfolio_simulation
from src.walk_forward_validation import (
    _assert_nested_bar_max_le,
    _date_offset_from_years,
    _max_bar_date_nested,
    aggregate_oos_results,
    _slice_data_dict_until,
)


def test_slice_data_dict_until():
    ix = pd.DatetimeIndex(pd.date_range("2024-01-02", periods=5, freq="B"))
    df = pd.DataFrame({"Close": range(len(ix))}, index=ix)
    d = _slice_data_dict_until({10: {"X": df}}, pd.Timestamp("2024-01-04"))
    assert len(d[10]["X"]) == 3


def test_max_bar_date_nested():
    ix = pd.DatetimeIndex(pd.date_range("2024-01-02", periods=3, freq="B"))
    df = pd.DataFrame({"Close": range(len(ix))}, index=ix)
    mx = _max_bar_date_nested({10: {"A": df}})
    assert mx == pd.Timestamp("2024-01-04").normalize()


def test_assert_nested_bar_max_le_pass():
    ix = pd.DatetimeIndex(pd.date_range("2024-01-02", periods=2, freq="B"))
    df = pd.DataFrame({"Close": [1, 2]}, index=ix)
    _assert_nested_bar_max_le({10: {"A": df}}, pd.Timestamp("2024-01-03"), "t")


def test_date_offset_from_years_yarim_yil():
    off = _date_offset_from_years(0.5)
    assert off.months == 6


def test_aggregate_oos_yeni_metrikler():
    rows = [
        {
            "test_excess_vs_spy": 0.1,
            "test_dd_adjusted_score": 0.2,
            "test_cumulative_return": 0.05,
            "test_max_drawdown": -0.1,
            "selected_breakout_lookback": 10,
            "selected_volume_spike_multiplier": 1.5,
        },
        {
            "test_excess_vs_spy": -0.1,
            "test_dd_adjusted_score": -0.2,
            "test_cumulative_return": -0.02,
            "test_max_drawdown": -0.2,
            "selected_breakout_lookback": 10,
            "selected_volume_spike_multiplier": 1.5,
        },
    ]
    agg = aggregate_oos_results(rows)[0]
    assert agg["oos_positive_ratio"] == 0.5
    assert agg["oos_negative_ratio"] == 0.5
    assert agg["consistency_score"] == 0.5
    assert agg["oos_positive_excess_ratio"] == 0.5


def test_assert_nested_bar_max_le_fail():
    ix = pd.DatetimeIndex(pd.date_range("2024-01-02", periods=2, freq="B"))
    df = pd.DataFrame({"Close": [1, 2]}, index=ix)
    with pytest.raises(AssertionError):
        _assert_nested_bar_max_le({10: {"A": df}}, pd.Timestamp("2024-01-01"), "t")


def test_run_portfolio_entry_date_end_exclusive():
    """Üst sınır hariç: son gün trade listesine girmemeli."""
    d0 = pd.Timestamp("2024-06-03")
    d1 = pd.Timestamp("2024-06-04")
    idx = pd.DatetimeIndex([d0, d1])
    df = pd.DataFrame(
        {
            "Close": [100.0, 102.0],
            "Volume": [1e6, 2e6],
            "SMA20": [99.0, 100.0],
            "SMA50": [98.0, 99.0],
            "RSI14": [50.0, 51.0],
            "PrevHigh20": [95.0, 96.0],
            "PrevAvgVolume20": [5e5, 6e5],
            "breakout_strength": [0.0, 0.0],
            "volume_ratio": [1.0, 1.0],
            "trend_strength": [0.0, 0.0],
            "rs_score": [0.5, 0.5],
        },
        index=idx,
    )
    r = run_portfolio_simulation(
        {"T": df},
        max_positions=5,
        entry_date_start=d0,
        entry_date_end=d1,
        entry_date_end_exclusive=True,
        volume_spike_multiplier=1.0,
    )
    assert r.total_trades == 0 or all(
        pd.Timestamp(et.trade.entry_date).normalize() < d1 for et in r.enriched_trades
    )
