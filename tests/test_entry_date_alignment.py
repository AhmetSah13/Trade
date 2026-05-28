# -*- coding: utf-8 -*-
"""Efektif tarih hizası ve giriş günü penceresi."""

from __future__ import annotations

import pandas as pd

from src.daily_signal_generator import (
    resolve_effective_signal_date,
    trade_entry_matches_signal_day,
)


def test_trade_entry_matches_tam_gun():
    d = pd.Timestamp("2024-06-03")
    assert trade_entry_matches_signal_day(d, d, 0)
    assert trade_entry_matches_signal_day(d, d, 1)


def test_trade_entry_matches_penceresi_is_gunu():
    eff = pd.Timestamp("2024-06-05")
    giris = pd.Timestamp("2024-06-04")
    assert trade_entry_matches_signal_day(giris, eff, 1)


def test_trade_entry_matches_penceresi_disinda():
    eff = pd.Timestamp("2024-06-05")
    giris = pd.Timestamp("2024-05-20")
    assert not trade_entry_matches_signal_day(giris, eff, 1)


def test_resolve_effective_ortak_takvim_kesisim():
    ix_a = pd.DatetimeIndex(pd.date_range("2024-06-03", periods=5, freq="B"))
    ix_b = ix_a[:-1]
    a = pd.DataFrame({"Close": range(len(ix_a))}, index=ix_a)
    b = pd.DataFrame({"Close": range(len(ix_b))}, index=ix_b)
    out = resolve_effective_signal_date({"A": a, "B": b}, "2024-06-30")
    assert out.normalize() == pd.Timestamp(ix_b[-1]).normalize()


def test_resolve_effective_as_of_onceki_bar():
    ix = pd.DatetimeIndex(pd.date_range("2024-06-03", periods=3, freq="B"))
    df = pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=ix)
    out = resolve_effective_signal_date({"X": df}, "2024-06-05")
    assert out.normalize() == pd.Timestamp("2024-06-05").normalize()
