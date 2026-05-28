# -*- coding: utf-8 -*-
"""Portfolio construction select_portfolio_signals testleri (90 gün roadmap)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.portfolio_construction import select_portfolio_signals


def test_select_portfolio_signals_respects_max_positions() -> None:
    """max_positions kadar sinyal seçilir."""
    df = pd.DataFrame([
        {"ticker": "A", "ranking_score": 10.0},
        {"ticker": "B", "ranking_score": 9.0},
        {"ticker": "C", "ranking_score": 8.0},
        {"ticker": "D", "ranking_score": 7.0},
        {"ticker": "E", "ranking_score": 6.0},
    ])
    out = select_portfolio_signals(df, max_positions=3)
    assert len(out) == 3
    assert list(out["ticker"]) == ["A", "B", "C"]


def test_select_portfolio_signals_sector_cap() -> None:
    """Sektör başına max 2 sinyal."""
    df = pd.DataFrame([
        {"ticker": "A1", "ranking_score": 10.0},
        {"ticker": "A2", "ranking_score": 9.0},
        {"ticker": "A3", "ranking_score": 8.0},
        {"ticker": "B1", "ranking_score": 7.0},
        {"ticker": "B2", "ranking_score": 6.0},
    ])
    sector_map = {"A1": "Tech", "A2": "Tech", "A3": "Tech", "B1": "Health", "B2": "Health"}
    out = select_portfolio_signals(df, max_positions=5, sector_map=sector_map, max_per_sector=2)
    assert len(out) == 4  # 2 Tech + 2 Health; A3 elenir
    tickers = set(out["ticker"].tolist())
    assert "A3" not in tickers


def test_select_portfolio_signals_empty_returns_empty() -> None:
    """Boş girdi boş döner."""
    out = select_portfolio_signals(pd.DataFrame(), max_positions=5)
    assert out.empty


def test_select_portfolio_signals_no_ranking_column_returns_head() -> None:
    """ranking_score yoksa ilk max_positions satır döner."""
    df = pd.DataFrame([{"ticker": "X", "other": 1}, {"ticker": "Y", "other": 2}])
    out = select_portfolio_signals(df, max_positions=1, ranking_column="ranking_score")
    assert len(out) == 1
