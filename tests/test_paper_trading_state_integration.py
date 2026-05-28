# -*- coding: utf-8 -*-
"""
Paper trading state katmanı integration testleri.
open_positions / trade_history / daily_portfolio_snapshot davranışı ve tutarlılığı.
Tracker state'i backtest'ten türetir; input olarak open_positions/trade_history okumaz.
Gerçek _write_state_files ve (gerektiğinde) main() kullanılır; sadece dış veri monkeypatch edilir.

Kullanılan gerçek fonksiyonlar:
- paper_trading_tracker._write_state_files (state CSV yazımı; open_positions, trade_history, daily_portfolio_snapshot)
- paper_trading_tracker.main (sadece test_state_reset_state: reset-state ile dosya silme)
- src.backtest.Trade (mock trade üretmek için)

Monkeypatch:
- test_state_reset_state: load_strategy_data boş dict döndürür; main erken çıkar, sadece unlink davranışı test edilir.

Tam state integration testleri (gerçek _write_state_files, mock Trade):
- test_state_new_position_is_added_to_open_positions
- test_state_closed_position_moves_from_open_positions_to_trade_history
- test_state_no_duplicate_position_when_same_open_processed_twice
- test_state_daily_portfolio_snapshot_is_written_with_expected_shape
- test_state_open_and_history_outputs_are_consistent
- test_state_open_and_close_same_day_produces_consistent_outputs

Reset + main() testi:
- test_state_reset_state_starts_from_clean_files

Not: Tracker open_positions/trade_history'yi input olarak okumaz; state backtest çıktısından türetilir.
latest_actions.csv bu modül tarafından yazılmaz; sadece reset-state ile silinir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from src.backtest import Trade
from src.paper_trading_tracker import _write_state_files


# -----------------------------------------------------------------------------
# Yardımcılar
# -----------------------------------------------------------------------------


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    if path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _make_mock_trade(
    ticker: str = "AAPL",
    entry_date: str = "2026-03-01",
    exit_date: str = "2026-03-21",
    entry_price: float = 100.0,
    exit_price: float = 105.0,
    return_pct: float = 0.05,
    exit_reason: str = "n_day_low_exit",
    ranking_score: float = 10.0,
) -> Trade:
    """Test için minimal Trade; _write_state_files'ın kullandığı alanlar dolu."""
    return Trade(
        ticker=ticker,
        entry_date=pd.Timestamp(entry_date),
        exit_date=pd.Timestamp(exit_date),
        entry_price_raw=entry_price,
        entry_price_effective=entry_price,
        exit_price_raw=exit_price,
        exit_price_effective=exit_price,
        exit_reason=exit_reason,
        return_pct=return_pct,
        max_drawdown_pct=0.0,
        breakout=True,
        volume_spike=True,
        trend_confirmation=True,
        score_at_entry=1,
        strategy_mode="breakout_volume_momentum_exit",
        ranking_score=ranking_score,
    )


def _ensure_minimal_state_dir(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# 1) Yeni pozisyon open_positions'a yazılır
# -----------------------------------------------------------------------------


def test_state_new_position_is_added_to_open_positions(tmp_path: Path) -> None:
    """
    _write_state_files ile tek açık pozisyon verildiğinde open_positions.csv'de ilgili ticker olur.
    Tam state integration: gerçek _write_state_files kullanılıyor.
    """
    state_dir = tmp_path / "paper_trading"
    _ensure_minimal_state_dir(state_dir)
    effective_date = pd.Timestamp("2026-03-15")
    open_trade = _make_mock_trade(
        ticker="AAPL",
        entry_date="2026-03-10",
        exit_date="2026-03-30",
    )

    _write_state_files(
        state_dir=state_dir,
        effective_date=effective_date,
        open_trades=[open_trade],
        closed_trades=[],
    )

    open_df = _read_csv(state_dir / "open_positions.csv")
    assert not open_df.empty
    assert "AAPL" in open_df["ticker"].tolist()
    assert open_df["ticker"].tolist().count("AAPL") == 1
    assert len(open_df) == 1

    hist_df = _read_csv(state_dir / "trade_history.csv")
    if not hist_df.empty:
        assert "ticker" in hist_df.columns


# -----------------------------------------------------------------------------
# 2) Kapanan pozisyon trade_history'ye taşınır
# -----------------------------------------------------------------------------


def test_state_closed_position_moves_from_open_positions_to_trade_history(
    tmp_path: Path,
) -> None:
    """
    _write_state_files ile closed_trades verildiğinde trade_history'de ilgili satırlar olur;
    open_positions boş veya o ticker yok.
    """
    state_dir = tmp_path / "paper_trading"
    _ensure_minimal_state_dir(state_dir)
    effective_date = pd.Timestamp("2026-03-25")
    closed_trade = _make_mock_trade(
        ticker="AAPL",
        entry_date="2026-03-01",
        exit_date="2026-03-25",
        exit_price=108.0,
        return_pct=0.08,
    )

    _write_state_files(
        state_dir=state_dir,
        effective_date=effective_date,
        open_trades=[],
        closed_trades=[closed_trade],
    )

    open_df = _read_csv(state_dir / "open_positions.csv")
    if not open_df.empty and "ticker" in open_df.columns:
        assert "AAPL" not in open_df["ticker"].tolist()

    hist_df = _read_csv(state_dir / "trade_history.csv")
    assert not hist_df.empty
    assert "AAPL" in hist_df["ticker"].tolist()
    assert "entry_date" in hist_df.columns and "exit_date" in hist_df.columns
    aapl = hist_df[hist_df["ticker"] == "AAPL"].iloc[0]
    assert pd.notna(aapl.get("exit_date"))
    assert len(hist_df[hist_df["ticker"] == "AAPL"]) == 1


# -----------------------------------------------------------------------------
# 3) Aynı açılış iki kez yazılsa bile dosya overwrite ile tek satır kalır
# -----------------------------------------------------------------------------


def test_state_no_duplicate_position_when_same_open_processed_twice(tmp_path: Path) -> None:
    """
    _write_state_files aynı open_trades ile iki kez çağrılırsa dosya her seferinde overwrite edilir;
    sonuçta tek satır (duplicate değil).
    """
    state_dir = tmp_path / "paper_trading"
    _ensure_minimal_state_dir(state_dir)
    effective_date = pd.Timestamp("2026-03-15")
    open_trade = _make_mock_trade(ticker="AAPL", entry_date="2026-03-10", exit_date="2026-03-30")

    _write_state_files(
        state_dir=state_dir,
        effective_date=effective_date,
        open_trades=[open_trade],
        closed_trades=[],
    )
    _write_state_files(
        state_dir=state_dir,
        effective_date=effective_date,
        open_trades=[open_trade],
        closed_trades=[],
    )

    open_df = _read_csv(state_dir / "open_positions.csv")
    assert open_df["ticker"].tolist().count("AAPL") == 1
    assert len(open_df) == 1
    hist_df = _read_csv(state_dir / "trade_history.csv")
    assert hist_df.empty or (hist_df.shape[0] == 0)


# -----------------------------------------------------------------------------
# 4) reset-state dosyaları temizler
# -----------------------------------------------------------------------------


def test_state_reset_state_starts_from_clean_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    main() --reset-state ile çağrıldığında state dosyaları silinir.
    load_strategy_data boş döndürülerek ağ çağrısı yapılmaz ve main erken çıkar.
    """
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "open_positions.csv").write_text("ticker,entry_date\nAAPL,2026-03-01\n")
    (state_dir / "trade_history.csv").write_text("ticker,entry_date,exit_date\n")
    (state_dir / "latest_actions.csv").write_text("ticker,action\n")
    (state_dir / "daily_portfolio_snapshot.csv").write_text("date,open_positions_count\n")
    (state_dir / "latest_signals.csv").write_text("ticker,signal_date\n")

    import src.paper_trading_tracker as pt
    monkeypatch.setattr(pt, "load_strategy_data", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        "sys.argv",
        ["paper_trading_tracker", "--reset-state", "--state-dir", str(state_dir)],
    )
    pt.main()

    assert not (state_dir / "open_positions.csv").exists()
    assert not (state_dir / "trade_history.csv").exists()
    assert not (state_dir / "latest_actions.csv").exists()
    assert not (state_dir / "daily_portfolio_snapshot.csv").exists()
    assert not (state_dir / "latest_signals.csv").exists()


# -----------------------------------------------------------------------------
# 5) daily_portfolio_snapshot şekli
# -----------------------------------------------------------------------------


def test_state_daily_portfolio_snapshot_is_written_with_expected_shape(tmp_path: Path) -> None:
    """
    _write_state_files çağrıldığında daily_portfolio_snapshot.csv oluşur ve beklenen kolonlara sahip olur.
    """
    state_dir = tmp_path / "paper_trading"
    _ensure_minimal_state_dir(state_dir)
    effective_date = pd.Timestamp("2026-03-15")

    _write_state_files(
        state_dir=state_dir,
        effective_date=effective_date,
        open_trades=[],
        closed_trades=[],
    )

    path = state_dir / "daily_portfolio_snapshot.csv"
    assert path.exists()
    snap_df = _read_csv(path)
    assert not snap_df.empty
    expected_cols = {"date", "open_positions_count", "total_closed_trades", "total_open_positions", "notes"}
    assert expected_cols.issubset(set(snap_df.columns))


# -----------------------------------------------------------------------------
# 6) Open ve history çıktıları tutarlı (latest_actions tracker tarafından yazılmıyor)
# -----------------------------------------------------------------------------


def test_state_open_and_history_outputs_are_consistent(tmp_path: Path) -> None:
    """
    Aynı anda hem açık hem kapanan pozisyonlar verildiğinde open_positions ve trade_history
    birbiriyle çelişmez; snapshot sayıları da uyumlu.
    """
    state_dir = tmp_path / "paper_trading"
    _ensure_minimal_state_dir(state_dir)
    effective_date = pd.Timestamp("2026-03-15")
    open_a = _make_mock_trade(ticker="AAPL", entry_date="2026-03-01", exit_date="2026-03-25", ranking_score=10.0)
    closed_b = _make_mock_trade(ticker="MSFT", entry_date="2026-02-15", exit_date="2026-03-14", ranking_score=9.0)

    _write_state_files(
        state_dir=state_dir,
        effective_date=effective_date,
        open_trades=[open_a],
        closed_trades=[closed_b],
    )

    open_df = _read_csv(state_dir / "open_positions.csv")
    hist_df = _read_csv(state_dir / "trade_history.csv")
    snap_df = _read_csv(state_dir / "daily_portfolio_snapshot.csv")

    assert "AAPL" in open_df["ticker"].tolist()
    assert "MSFT" not in open_df["ticker"].tolist()
    assert "MSFT" in hist_df["ticker"].tolist()
    assert "AAPL" not in hist_df["ticker"].tolist()
    assert len(open_df) == 1 and len(hist_df) == 1
    assert int(snap_df.iloc[-1]["total_open_positions"]) == 1
    assert int(snap_df.iloc[-1]["total_closed_trades"]) == 1


# -----------------------------------------------------------------------------
# 7) Aynı gün open+close senaryosu tutarlı çıktı üretir
# -----------------------------------------------------------------------------


def test_state_open_and_close_same_day_produces_consistent_outputs(tmp_path: Path) -> None:
    """
    Birden fazla açık ve birden fazla kapanan verildiğinde state dosyaları doğru setleri yansıtır.
    """
    state_dir = tmp_path / "paper_trading"
    _ensure_minimal_state_dir(state_dir)
    effective_date = pd.Timestamp("2026-03-15")
    open_trades = [
        _make_mock_trade(ticker="AAPL", entry_date="2026-03-10", exit_date="2026-03-30"),
        _make_mock_trade(ticker="MSFT", entry_date="2026-03-12", exit_date="2026-04-01"),
    ]
    closed_trades = [
        _make_mock_trade(ticker="NVDA", entry_date="2026-02-20", exit_date="2026-03-15"),
    ]

    _write_state_files(
        state_dir=state_dir,
        effective_date=effective_date,
        open_trades=open_trades,
        closed_trades=closed_trades,
    )

    open_df = _read_csv(state_dir / "open_positions.csv")
    hist_df = _read_csv(state_dir / "trade_history.csv")
    open_tickers = set(open_df["ticker"].tolist())
    hist_tickers = set(hist_df["ticker"].tolist())

    assert open_tickers == {"AAPL", "MSFT"}
    assert hist_tickers == {"NVDA"}
    assert len(open_df) == 2 and len(hist_df) == 1
    assert int(_read_csv(state_dir / "daily_portfolio_snapshot.csv").iloc[-1]["open_positions_count"]) == 2
    assert int(_read_csv(state_dir / "daily_portfolio_snapshot.csv").iloc[-1]["total_closed_trades"]) == 1
