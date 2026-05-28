# -*- coding: utf-8 -*-
"""
Portfolio engine (Phase 3) unit testleri.
load_portfolio_inputs, compute_position_allocations, build_portfolio_state, write_portfolio_outputs.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.position_sizer import (
    SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT,
    SIZING_MODE_EQUAL_WEIGHT,
    SIZING_MODE_FIXED_NOTIONAL,
)
from src.portfolio_engine import (
    PortfolioEngine,
    PRICE_SOURCE_ASOF_CLOSE,
    PRICE_SOURCE_ENTRY_FALLBACK,
    PRICE_SOURCE_PREVIOUS_CLOSE,
    build_portfolio_state,
    build_portfolio_state_from_snapshot,
    build_position_pnl_snapshot,
    compute_portfolio_exposure_metrics,
    compute_position_allocations,
    compute_realized_pnl,
    load_portfolio_inputs,
    run_portfolio_engine,
    write_portfolio_outputs,
)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_load_portfolio_inputs_empty_dir(tmp_path: Path) -> None:
    """state_dir boşsa dört DataFrame/None güvenli döner."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    exec_df, open_df, hist_df, last_equity = load_portfolio_inputs(state_dir)
    assert exec_df.empty
    assert open_df.empty
    assert hist_df.empty
    assert last_equity is None


def test_load_portfolio_inputs_reads_existing_files(tmp_path: Path) -> None:
    """Mevcut CSV'leri okur; daily_equity_curve varsa son satır last_equity olur."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame([
        {"ticker": "AAPL", "execution_status": "FILLED", "fill_price": 150.0},
    ]))
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame([
        {"ticker": "AAPL", "entry_price": 150.0, "position_weight": 0.2},
    ]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]))
    _write_csv(state_dir / "daily_equity_curve.csv", pd.DataFrame([
        {"date": "2026-03-01", "equity": 100_000.0, "cash": 80_000.0, "invested": 20_000.0},
    ]))

    exec_df, open_df, hist_df, last_equity = load_portfolio_inputs(state_dir)
    assert len(exec_df) == 1
    assert len(open_df) == 1
    assert last_equity is not None and len(last_equity) == 1
    assert last_equity["equity"].iloc[0] == 100_000.0


def test_compute_position_allocations_empty() -> None:
    """Boş open_positions → boş snapshot."""
    open_df = pd.DataFrame(columns=["ticker", "entry_price", "position_weight"])
    out = compute_position_allocations(open_df, initial_capital=100_000.0, max_positions=5)
    assert out.empty


def test_compute_position_allocations_equal_weight() -> None:
    """Equal weight: her pozisyon initial_capital * weight ile cost; current_price=entry → unrealized=0."""
    open_df = pd.DataFrame([
        {"ticker": "AAPL", "entry_price": 100.0, "position_weight": 0.2},
        {"ticker": "MSFT", "entry_price": 200.0, "position_weight": 0.2},
    ])
    out = compute_position_allocations(open_df, initial_capital=100_000.0, max_positions=5)
    assert len(out) == 2
    assert out["shares"].tolist() == [200.0, 100.0]
    assert out["cost"].tolist() == [20_000.0, 20_000.0]
    assert out["market_value"].tolist() == [20_000.0, 20_000.0]
    assert out["unrealized_pnl"].tolist() == [0.0, 0.0]
    assert out["price_source"].tolist() == ["entry_price_fallback", "entry_price_fallback"]


def test_build_portfolio_state_no_positions() -> None:
    """Açık pozisyon yoksa cash=initial_capital, equity=initial_capital."""
    open_df = pd.DataFrame(columns=["ticker", "entry_price", "position_weight"])
    hist_df = pd.DataFrame(columns=["ticker"])
    exec_df = pd.DataFrame(columns=["ticker", "execution_status"])
    state, equity_row, snapshot = build_portfolio_state(
        open_df, hist_df, exec_df,
        initial_capital=100_000.0, max_positions=5,
    )
    assert state["cash_balance"] == 100_000.0
    assert state["invested_capital"] == 0.0
    assert state["total_equity"] == 100_000.0
    assert state["open_positions_count"] == 0
    assert snapshot.empty


def test_build_portfolio_state_with_positions() -> None:
    """İki pozisyon: invested = 40k, cash = 60k, equity = 100k."""
    open_df = pd.DataFrame([
        {"ticker": "AAPL", "entry_price": 100.0, "position_weight": 0.2},
        {"ticker": "MSFT", "entry_price": 200.0, "position_weight": 0.2},
    ])
    hist_df = pd.DataFrame(columns=["ticker"])
    exec_df = pd.DataFrame(columns=["ticker", "execution_status"])
    state, equity_row, snapshot = build_portfolio_state(
        open_df, hist_df, exec_df,
        initial_capital=100_000.0, max_positions=5,
    )
    assert state["invested_capital"] == 40_000.0
    assert state["cash_balance"] == 60_000.0
    assert state["total_equity"] == 100_000.0
    assert state["open_positions_count"] == 2
    assert len(snapshot) == 2
    assert equity_row["equity"] == 100_000.0
    assert equity_row["cash"] == 60_000.0


def test_write_portfolio_outputs_overwrite_semantics(tmp_path: Path) -> None:
    """portfolio_state.csv ve position_pnl_snapshot.csv overwrite; aynı run iki kez yazınca tek satır."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    portfolio_state = {
        "as_of_date": None,
        "initial_capital": 100_000.0,
        "cash_balance": 80_000.0,
        "invested_capital": 20_000.0,
        "total_equity": 100_000.0,
        "realized_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "open_positions_count": 1,
        "filled_count_today": 1,
    }
    equity_row = {"date": None, "equity": 100_000.0, "cash": 80_000.0, "invested": 20_000.0, "realized_pnl_cumul": 0.0, "unrealized_pnl": 0.0}
    snapshot = pd.DataFrame([{"ticker": "AAPL", "entry_price": 100.0, "shares": 200.0, "market_value": 20_000.0}])

    write_portfolio_outputs(state_dir, portfolio_state, equity_row, snapshot)
    write_portfolio_outputs(state_dir, portfolio_state, equity_row, snapshot)

    state_df = pd.read_csv(state_dir / "portfolio_state.csv")
    assert len(state_df) == 1
    snap_df = pd.read_csv(state_dir / "position_pnl_snapshot.csv")
    assert len(snap_df) == 1


def test_write_portfolio_outputs_equity_curve_append(tmp_path: Path) -> None:
    """daily_equity_curve.csv append; iki write ile iki satır."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    portfolio_state = {
        "as_of_date": None,
        "initial_capital": 100_000.0,
        "cash_balance": 100_000.0,
        "invested_capital": 0.0,
        "total_equity": 100_000.0,
        "realized_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "open_positions_count": 0,
        "filled_count_today": 0,
    }
    equity_row = {"date": None, "equity": 100_000.0, "cash": 100_000.0, "invested": 0.0, "realized_pnl_cumul": 0.0, "unrealized_pnl": 0.0}
    snapshot = pd.DataFrame()

    write_portfolio_outputs(state_dir, portfolio_state, equity_row, snapshot)
    write_portfolio_outputs(state_dir, portfolio_state, equity_row, snapshot)

    curve_df = pd.read_csv(state_dir / "daily_equity_curve.csv")
    assert len(curve_df) == 2


# -----------------------------------------------------------------------------
# Phase 3.2: Mark-to-market pricing tests
# -----------------------------------------------------------------------------


def test_build_position_pnl_snapshot_uses_asof_close() -> None:
    """as_of_date'ta Close varsa current_price o değer, price_source=asof_close."""
    open_df = pd.DataFrame([
        {"ticker": "AAPL", "entry_date": "2026-03-01", "entry_price": 100.0, "position_weight": 0.2},
    ])
    as_of = pd.Timestamp("2026-03-15")
    price_data = {
        "AAPL": pd.DataFrame(
            {"Close": [98.0, 102.0, 105.0]},
            index=pd.DatetimeIndex(["2026-03-14", "2026-03-15", "2026-03-16"]),
        ),
    }
    out = build_position_pnl_snapshot(
        open_df, price_data, as_of, initial_capital=100_000.0, max_positions=5
    )
    assert len(out) == 1
    assert out["current_price"].iloc[0] == 102.0
    assert out["price_source"].iloc[0] == PRICE_SOURCE_ASOF_CLOSE
    cost = out["cost"].iloc[0]
    market_value = out["market_value"].iloc[0]
    assert market_value == 100_000.0 * 0.2 / 100.0 * 102.0
    assert out["unrealized_pnl"].iloc[0] == market_value - cost


def test_build_position_pnl_snapshot_falls_back_to_previous_close() -> None:
    """as_of_date'ta fiyat yoksa önceki günün Close kullanılır."""
    open_df = pd.DataFrame([
        {"ticker": "MSFT", "entry_date": "2026-03-01", "entry_price": 200.0, "position_weight": 0.2},
    ])
    as_of = pd.Timestamp("2026-03-20")
    price_data = {
        "MSFT": pd.DataFrame(
            {"Close": [198.0, 205.0]},
            index=pd.DatetimeIndex(["2026-03-18", "2026-03-19"]),
        ),
    }
    out = build_position_pnl_snapshot(
        open_df, price_data, as_of, initial_capital=100_000.0, max_positions=5
    )
    assert len(out) == 1
    assert out["current_price"].iloc[0] == 205.0
    assert out["price_source"].iloc[0] == PRICE_SOURCE_PREVIOUS_CLOSE
    assert out["unrealized_pnl"].iloc[0] != 0


def test_build_position_pnl_snapshot_falls_back_to_entry_price_when_no_data() -> None:
    """Fiyat verisi yoksa current_price=entry_price, unrealized_pnl=0."""
    open_df = pd.DataFrame([
        {"ticker": "NVDA", "entry_date": "2026-03-01", "entry_price": 150.0, "position_weight": 0.2},
    ])
    as_of = pd.Timestamp("2026-03-15")
    price_data: dict = {}
    out = build_position_pnl_snapshot(
        open_df, price_data, as_of, initial_capital=100_000.0, max_positions=5
    )
    assert len(out) == 1
    assert out["current_price"].iloc[0] == 150.0
    assert out["unrealized_pnl"].iloc[0] == 0.0
    assert out["price_source"].iloc[0] == PRICE_SOURCE_ENTRY_FALLBACK


def test_build_portfolio_state_uses_market_value_for_equity() -> None:
    """Equity = cash + open_market_value (mark-to-market), not cash + invested."""
    snapshot = pd.DataFrame([
        {"ticker": "AAPL", "cost": 20_000.0, "market_value": 22_000.0, "unrealized_pnl": 2_000.0},
        {"ticker": "MSFT", "cost": 20_000.0, "market_value": 19_000.0, "unrealized_pnl": -1_000.0},
    ])
    state, equity_row, _ = build_portfolio_state_from_snapshot(
        snapshot, initial_capital=100_000.0
    )
    invested = 40_000.0
    open_market_value = 41_000.0
    cash = 100_000.0 - invested
    assert state["equity"] == cash + open_market_value
    assert state["total_equity"] == cash + open_market_value
    assert state["unrealized_pnl"] == 1_000.0
    assert equity_row["equity"] == cash + open_market_value


def test_run_portfolio_engine_writes_mark_to_market_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_portfolio_engine mark fiyat fetch patch ile çalışır; dosyalar yazılır, unrealized/equity dolu."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame([
        {"ticker": "AAPL", "entry_date": "2026-03-01", "entry_price": 100.0, "position_weight": 0.2},
    ]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(columns=["ticker", "execution_status"]))

    def fake_fetch(tickers: list, period: str) -> dict:
        return {
            "AAPL": pd.DataFrame(
                {"Close": [105.0]},
                index=pd.DatetimeIndex(["2026-03-15"]),
            ),
        }

    import src.portfolio_engine as pe
    monkeypatch.setattr(pe, "_fetch_mark_prices_for_tickers", fake_fetch)

    run_portfolio_engine(
        state_dir=state_dir,
        initial_capital=100_000.0,
        max_positions=5,
        as_of_date="2026-03-15",
    )

    assert (state_dir / "portfolio_state.csv").exists()
    assert (state_dir / "position_pnl_snapshot.csv").exists()
    assert (state_dir / "daily_equity_curve.csv").exists()
    state_df = pd.read_csv(state_dir / "portfolio_state.csv")
    assert len(state_df) == 1
    assert "unrealized_pnl" in state_df.columns
    assert "total_equity" in state_df.columns
    snap_df = pd.read_csv(state_dir / "position_pnl_snapshot.csv")
    assert "current_price" in snap_df.columns
    assert "price_source" in snap_df.columns
    curve_df = pd.read_csv(state_dir / "daily_equity_curve.csv")
    assert len(curve_df) >= 1
    assert "equity" in curve_df.columns


def test_position_snapshot_schema_contains_pricing_fields() -> None:
    """Snapshot çıktısında current_price, market_value, unrealized_pnl, price_source ve sizing alanları bulunur."""
    open_df = pd.DataFrame([
        {"ticker": "AAPL", "entry_date": "2026-03-01", "entry_price": 100.0, "position_weight": 0.2},
    ])
    price_data = {
        "AAPL": pd.DataFrame(
            {"Close": [110.0]},
            index=pd.DatetimeIndex(["2026-03-15"]),
        ),
    }
    out = build_position_pnl_snapshot(
        open_df, price_data, pd.Timestamp("2026-03-15"), 100_000.0, 5
    )
    assert "current_price" in out.columns
    assert "market_value" in out.columns
    assert "unrealized_pnl" in out.columns
    assert "price_source" in out.columns
    assert "sizing_mode" in out.columns
    assert "allocation" in out.columns
    assert "target_weight_used" in out.columns
    assert out["price_source"].iloc[0] == PRICE_SOURCE_ASOF_CLOSE


# -----------------------------------------------------------------------------
# Phase 3.3: Realized PnL from trade_history
# -----------------------------------------------------------------------------


def test_compute_realized_pnl_single_trade() -> None:
    """Tek kapanan trade: realized = exit_value - entry_cost."""
    hist = pd.DataFrame([{
        "ticker": "AAPL",
        "entry_price": 100.0,
        "exit_price": 110.0,
        "position_weight": 0.2,
    }])
    total, per_trade = compute_realized_pnl(hist, initial_capital=100_000.0)
    # allocation = 20k, shares = 200, entry_cost = 20k, exit_value = 22k, pnl = 2k
    assert total == 2_000.0
    assert len(per_trade) == 1
    assert per_trade.iloc[0] == 2_000.0


def test_compute_realized_pnl_multiple_trades() -> None:
    """Birden fazla kapanan trade: toplam realized toplamı doğru."""
    hist = pd.DataFrame([
        {"ticker": "A", "entry_price": 100.0, "exit_price": 105.0, "position_weight": 0.2},
        {"ticker": "B", "entry_price": 200.0, "exit_price": 190.0, "position_weight": 0.2},
    ])
    total, per_trade = compute_realized_pnl(hist, initial_capital=100_000.0)
    # A: 20k/100=200 shares, exit 21k, pnl +1k. B: 20k/200=100 shares, exit 19k, pnl -1k. total=0
    assert total == 0.0
    assert len(per_trade) == 2
    assert per_trade.iloc[0] == 1_000.0
    assert per_trade.iloc[1] == -1_000.0


def test_portfolio_equity_includes_realized_pnl() -> None:
    """Açık pozisyonlar + kapanan trade'ler: equity = cash + open_market_value + realized_pnl."""
    snapshot = pd.DataFrame([
        {"ticker": "AAPL", "cost": 20_000.0, "market_value": 21_000.0, "unrealized_pnl": 1_000.0},
    ])
    hist = pd.DataFrame([{
        "ticker": "MSFT", "entry_price": 200.0, "exit_price": 210.0, "position_weight": 0.2,
    }])
    state, equity_row, _ = build_portfolio_state_from_snapshot(
        snapshot, initial_capital=100_000.0, trade_history=hist
    )
    # realized: 20k/200=100 shares, exit 21k, pnl=1k. invested=20k, cash=80k, open_mv=21k, equity=80k+21k+1k=102k
    assert state["realized_pnl"] == 1_000.0
    assert state["equity"] == 102_000.0
    assert equity_row["realized_pnl_cumul"] == 1_000.0


def test_run_portfolio_engine_with_closed_trades(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """trade_history dolu iken run_portfolio_engine; portfolio_state realized_pnl dolu."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker", "entry_price", "position_weight"]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame([
        {"ticker": "X", "entry_price": 50.0, "exit_price": 55.0, "position_weight": 0.2},
    ]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(columns=["ticker", "execution_status"]))

    import src.portfolio_engine as pe
    monkeypatch.setattr(pe, "_fetch_mark_prices_for_tickers", lambda tickers, period: {})

    run_portfolio_engine(state_dir=state_dir, initial_capital=100_000.0, max_positions=5)

    state_df = pd.read_csv(state_dir / "portfolio_state.csv")
    assert "realized_pnl" in state_df.columns
    # 20k/50=400 shares, exit 22k, cost 20k, pnl=2k
    assert float(state_df["realized_pnl"].iloc[0]) == 2_000.0


def test_realized_pnl_zero_when_no_history() -> None:
    """trade_history boş veya kolon yoksa realized_pnl == 0."""
    total1, _ = compute_realized_pnl(pd.DataFrame(), initial_capital=100_000.0)
    assert total1 == 0.0
    total2, _ = compute_realized_pnl(
        pd.DataFrame(columns=["ticker", "entry_date"]),
        initial_capital=100_000.0,
    )
    assert total2 == 0.0


def test_equity_curve_records_realized_component() -> None:
    """daily_equity_curve satırında realized_pnl_cumul bulunur."""
    snapshot = pd.DataFrame([])
    hist = pd.DataFrame([{"ticker": "Z", "entry_price": 10.0, "exit_price": 12.0, "position_weight": 0.2}])
    _, equity_row, _ = build_portfolio_state_from_snapshot(
        snapshot, initial_capital=100_000.0, trade_history=hist
    )
    assert "realized_pnl_cumul" in equity_row
    # 20k/10=2000 shares, exit 24k, cost 20k, pnl=4k
    assert equity_row["realized_pnl_cumul"] == 4_000.0


# -----------------------------------------------------------------------------
# Phase 3.4: Exposure / utilization / concentration metrics
# -----------------------------------------------------------------------------


def test_compute_portfolio_exposure_metrics_empty() -> None:
    """Pozisyon yok: equity=initial_capital, exposure metrikleri güvenli ve çoğunlukla 0."""
    snapshot = pd.DataFrame(columns=["ticker", "market_value"])
    equity = 100_000.0
    cash = 100_000.0
    open_mv = 0.0
    n_pos = 0
    max_pos = 5
    out = compute_portfolio_exposure_metrics(
        snapshot, equity, cash, open_mv, n_pos, max_pos
    )
    assert out["gross_exposure"] == 0.0
    assert out["invested_ratio"] == 0.0
    assert out["cash_ratio"] == 1.0
    assert out["utilization_ratio"] == 0.0
    assert out["largest_position_value"] == 0.0
    assert out["largest_position_weight"] == 0.0
    assert out["average_position_value"] == 0.0


def test_compute_portfolio_exposure_metrics_with_positions() -> None:
    """Bilinen market_value ile snapshot: gross_exposure, ratios, largest doğru."""
    snapshot = pd.DataFrame([
        {"ticker": "A", "market_value": 15_000.0},
        {"ticker": "B", "market_value": 25_000.0},
    ])
    open_mv = 40_000.0
    cash = 60_000.0
    equity = 100_000.0
    n_pos = 2
    max_pos = 5
    out = compute_portfolio_exposure_metrics(
        snapshot, equity, cash, open_mv, n_pos, max_pos
    )
    assert out["gross_exposure"] == 40_000.0
    assert out["invested_ratio"] == 0.4
    assert out["cash_ratio"] == 0.6
    assert out["utilization_ratio"] == 0.4  # 2/5
    assert out["largest_position_value"] == 25_000.0
    assert out["largest_position_weight"] == 0.25  # 25k/100k
    assert out["average_position_value"] == 20_000.0


def test_build_portfolio_state_includes_exposure_fields() -> None:
    """build_portfolio_state_from_snapshot çıktısında yeni exposure alanları var ve doğru."""
    snapshot = pd.DataFrame([
        {"ticker": "X", "cost": 20_000.0, "market_value": 22_000.0, "unrealized_pnl": 2_000.0},
    ])
    state, equity_row, _ = build_portfolio_state_from_snapshot(
        snapshot, initial_capital=100_000.0, max_positions=5
    )
    assert state["gross_exposure"] == 22_000.0
    assert state["invested_ratio"] == pytest.approx(22_000.0 / 102_000.0)  # equity = 80k+22k
    assert state["utilization_ratio"] == 0.2  # 1/5
    assert state["largest_position_value"] == 22_000.0
    assert state["largest_position_weight"] == pytest.approx(22_000.0 / 102_000.0)
    assert "average_position_value" in state
    assert equity_row["gross_exposure"] == 22_000.0
    assert "utilization_ratio" in equity_row


def test_run_portfolio_engine_writes_exposure_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: portfolio_state.csv ve daily_equity_curve.csv yeni exposure alanlarını içerir."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame([
        {"ticker": "AAPL", "entry_date": "2026-03-01", "entry_price": 100.0, "position_weight": 0.2},
    ]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(columns=["ticker", "execution_status"]))

    def fake_fetch(tickers: list, period: str) -> dict:
        return {
            "AAPL": pd.DataFrame(
                {"Close": [105.0]},
                index=pd.DatetimeIndex(["2026-03-15"]),
            ),
        }

    import src.portfolio_engine as pe
    monkeypatch.setattr(pe, "_fetch_mark_prices_for_tickers", fake_fetch)
    run_portfolio_engine(
        state_dir=state_dir, initial_capital=100_000.0, max_positions=5, as_of_date="2026-03-15"
    )

    state_df = pd.read_csv(state_dir / "portfolio_state.csv")
    for col in ["gross_exposure", "invested_ratio", "cash_ratio", "utilization_ratio",
                "largest_position_value", "largest_position_weight"]:
        assert col in state_df.columns
    curve_df = pd.read_csv(state_dir / "daily_equity_curve.csv")
    assert "gross_exposure" in curve_df.columns
    assert "utilization_ratio" in curve_df.columns


# -----------------------------------------------------------------------------
# Phase 3.5: Position Sizing Engine entegrasyonu
# -----------------------------------------------------------------------------


def test_build_position_pnl_snapshot_uses_fixed_notional_mode() -> None:
    """build_position_pnl_snapshot fixed_notional modunda allocation = fixed_notional, shares buna göre."""
    open_df = pd.DataFrame([
        {"ticker": "A", "entry_date": "2026-03-01", "entry_price": 50.0},
    ])
    price_data = {"A": pd.DataFrame({"Close": [52.0]}, index=pd.DatetimeIndex(["2026-03-15"]))}
    out = build_position_pnl_snapshot(
        open_df, price_data, pd.Timestamp("2026-03-15"), 100_000.0, 5,
        sizing_mode=SIZING_MODE_FIXED_NOTIONAL, fixed_notional=10_000.0,
    )
    assert len(out) == 1
    assert out["sizing_mode"].iloc[0] == SIZING_MODE_FIXED_NOTIONAL
    assert out["allocation"].iloc[0] == 10_000.0
    assert out["shares"].iloc[0] == 200.0  # 10000/50
    assert out["cost"].iloc[0] == 10_000.0
    assert out["market_value"].iloc[0] == 200.0 * 52.0


def test_build_position_pnl_snapshot_uses_equal_weight_mode() -> None:
    """build_position_pnl_snapshot equal_weight modunda allocation = current_equity * target_weight."""
    open_df = pd.DataFrame([
        {"ticker": "B", "entry_date": "2026-03-01", "entry_price": 100.0, "position_weight": 0.2},
    ])
    price_data = {"B": pd.DataFrame({"Close": [105.0]}, index=pd.DatetimeIndex(["2026-03-15"]))}
    out = build_position_pnl_snapshot(
        open_df, price_data, pd.Timestamp("2026-03-15"), 100_000.0, 5,
        sizing_mode=SIZING_MODE_EQUAL_WEIGHT,
    )
    assert len(out) == 1
    assert out["sizing_mode"].iloc[0] == SIZING_MODE_EQUAL_WEIGHT
    assert out["allocation"].iloc[0] == 20_000.0
    assert out["target_weight_used"].iloc[0] == 0.2
    assert out["shares"].iloc[0] == 200.0
    assert out["cost"].iloc[0] == 20_000.0


def test_build_position_pnl_snapshot_uses_active_slot_equal_weight_mode() -> None:
    """build_position_pnl_snapshot active_slot_equal_weight: allocation = current_equity / max_positions."""
    open_df = pd.DataFrame([
        {"ticker": "C", "entry_date": "2026-03-01", "entry_price": 40.0},
    ])
    price_data = {"C": pd.DataFrame({"Close": [42.0]}, index=pd.DatetimeIndex(["2026-03-15"]))}
    out = build_position_pnl_snapshot(
        open_df, price_data, pd.Timestamp("2026-03-15"), 100_000.0, 5,
        sizing_mode=SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT,
    )
    assert len(out) == 1
    assert out["sizing_mode"].iloc[0] == SIZING_MODE_ACTIVE_SLOT_EQUAL_WEIGHT
    assert out["allocation"].iloc[0] == 20_000.0  # 100k/5
    assert out["shares"].iloc[0] == 500.0


def test_compute_realized_pnl_respects_sizing_mode() -> None:
    """compute_realized_pnl fixed_notional ve equal_weight ile tutarlı shares/allocation kullanır."""
    hist = pd.DataFrame([
        {"ticker": "X", "entry_price": 100.0, "exit_price": 110.0, "position_weight": 0.2},
    ])
    # equal_weight, 0.2 -> 20k allocation, 200 shares, pnl = 200*(110-100)=2k
    total_eq, _ = compute_realized_pnl(hist, 100_000.0, sizing_mode=SIZING_MODE_EQUAL_WEIGHT, max_positions=5)
    assert total_eq == 2_000.0
    # fixed_notional 10k -> 100 shares, pnl = 100*10 = 1k
    total_fixed, _ = compute_realized_pnl(
        hist, 100_000.0, sizing_mode=SIZING_MODE_FIXED_NOTIONAL, fixed_notional=10_000.0,
    )
    assert total_fixed == 1_000.0


def test_run_portfolio_engine_with_sizing_mode_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_portfolio_engine --sizing-mode ve --fixed-notional ile çalışır; snapshot sizing alanları dolu."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame([
        {"ticker": "AAPL", "entry_date": "2026-03-01", "entry_price": 100.0},
    ]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker"]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame(columns=["ticker", "execution_status"]))

    def fake_fetch(tickers: list, period: str) -> dict:
        return {
            "AAPL": pd.DataFrame(
                {"Close": [105.0]},
                index=pd.DatetimeIndex(["2026-03-15"]),
            ),
        }
    import src.portfolio_engine as pe
    monkeypatch.setattr(pe, "_fetch_mark_prices_for_tickers", fake_fetch)

    run_portfolio_engine(
        state_dir=state_dir,
        initial_capital=100_000.0,
        max_positions=5,
        as_of_date="2026-03-15",
        sizing_mode=SIZING_MODE_FIXED_NOTIONAL,
        fixed_notional=8_000.0,
    )

    snap_df = pd.read_csv(state_dir / "position_pnl_snapshot.csv")
    assert "sizing_mode" in snap_df.columns
    assert "allocation" in snap_df.columns
    assert "target_weight_used" in snap_df.columns
    assert snap_df["sizing_mode"].iloc[0] == SIZING_MODE_FIXED_NOTIONAL
    assert float(snap_df["allocation"].iloc[0]) == 8_000.0
    assert float(snap_df["shares"].iloc[0]) == 80.0  # 8000/100


def test_portfolio_engine_select_positions_caps_to_max_positions() -> None:
    df = pd.DataFrame(
        [
            {"ticker": f"T{i}", "strategy_type": "breakout", "signal_date": "2026-03-24"}
            for i in range(10)
        ]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    out = engine.select_positions(df)
    assert len(out) == 5


def test_portfolio_engine_select_positions_takes_all_when_less_than_max() -> None:
    df = pd.DataFrame(
        [
            {"ticker": f"T{i}", "strategy_type": "breakout", "signal_date": "2026-03-24"}
            for i in range(3)
        ]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    out = engine.select_positions(df)
    assert len(out) == 3


def test_portfolio_engine_allocate_capital_equal_weight() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "AAPL", "strategy_type": "breakout", "signal_date": "2026-03-24"},
            {"ticker": "MSFT", "strategy_type": "pead", "signal_date": "2026-03-24"},
            {"ticker": "NVDA", "strategy_type": "breakout", "signal_date": "2026-03-24"},
        ]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    out = engine.allocate_capital(df)
    assert "weight" in out.columns
    assert "allocated_capital" in out.columns
    assert (out["weight"] - (1.0 / 3.0)).abs().max() < 1e-12
    assert (out["allocated_capital"] - (1.0 / 3.0)).abs().max() < 1e-12


def test_portfolio_engine_empty_input_returns_empty_output() -> None:
    df = pd.DataFrame(columns=["ticker", "strategy_type", "signal_date"])
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    selected = engine.select_positions(df)
    allocated = engine.allocate_capital(selected)
    assert selected.empty
    assert allocated.empty
    assert "weight" in allocated.columns
    assert "allocated_capital" in allocated.columns


def test_portfolio_engine_mixed_signals_pead_gets_higher_weight() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "AAPL", "strategy_type": "pead", "signal_date": "2026-03-24"},
            {"ticker": "MSFT", "strategy_type": "breakout", "signal_date": "2026-03-24"},
        ]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0, "max_weight_per_position": 0.8})
    selected = engine.select_positions(df)
    allocated = engine.allocate_capital(selected)
    pead_w = float(allocated.loc[allocated["strategy_type"] == "pead", "weight"].iloc[0])
    brk_w = float(allocated.loc[allocated["strategy_type"] == "breakout", "weight"].iloc[0])
    assert pead_w > brk_w


def test_portfolio_engine_sorting_selects_pead_first_when_capacity_one() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "MSFT", "strategy_type": "breakout", "signal_date": "2026-03-24"},
            {"ticker": "AAPL", "strategy_type": "pead", "signal_date": "2026-03-24"},
        ]
    )
    engine = PortfolioEngine({"max_positions": 1, "capital": 1.0})
    out = engine.select_positions(df)
    assert len(out) == 1
    assert out.iloc[0]["strategy_type"] == "pead"


def test_portfolio_engine_weight_sum_is_one() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "AAPL", "strategy_type": "pead", "signal_date": "2026-03-24"},
            {"ticker": "MSFT", "strategy_type": "breakout", "signal_date": "2026-03-24"},
            {"ticker": "NVDA", "strategy_type": "breakout", "signal_date": "2026-03-24"},
        ]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    allocated = engine.allocate_capital(engine.select_positions(df))
    assert abs(float(allocated["weight"].sum()) - 1.0) < 1e-12


def test_portfolio_engine_allocate_fallback_equal_weight_when_score_missing() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "AAPL", "strategy_type": "pead", "signal_date": "2026-03-24"},
            {"ticker": "MSFT", "strategy_type": "breakout", "signal_date": "2026-03-24"},
        ]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    allocated = engine.allocate_capital(df)  # score kolonu yok -> fallback
    assert (allocated["weight"] - 0.5).abs().max() < 1e-12


def test_portfolio_engine_v3_high_vol_gets_lower_weight() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "LOWV", "strategy_type": "breakout", "signal_date": "2026-03-24", "score": 1.0},
            {"ticker": "HIGHV", "strategy_type": "breakout", "signal_date": "2026-03-24", "score": 1.0},
        ]
    )
    low_vol_prices = pd.Series(
        [100, 100.2, 100.1, 100.25, 100.2, 100.3, 100.35, 100.4, 100.5, 100.45]
    )
    high_vol_prices = pd.Series(
        [100, 110, 95, 112, 90, 115, 88, 118, 85, 120]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0, "max_weight_per_position": 0.8})
    allocated = engine.allocate_capital(
        df,
        price_data_by_ticker={"LOWV": low_vol_prices, "HIGHV": high_vol_prices},
    )
    low_w = float(allocated.loc[allocated["ticker"] == "LOWV", "weight"].iloc[0])
    high_w = float(allocated.loc[allocated["ticker"] == "HIGHV", "weight"].iloc[0])
    assert low_w > high_w


def test_portfolio_engine_v3_low_vol_gets_higher_weight() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "A", "strategy_type": "breakout", "signal_date": "2026-03-24", "score": 1.0},
            {"ticker": "B", "strategy_type": "breakout", "signal_date": "2026-03-24", "score": 1.0},
        ]
    )
    a_prices = pd.Series([100, 100.1, 100.2, 100.25, 100.3, 100.35, 100.4, 100.45, 100.5, 100.55])
    b_prices = pd.Series([100, 108, 94, 111, 92, 113, 90, 114, 88, 116])
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0, "max_weight_per_position": 0.8})
    allocated = engine.allocate_capital(df, price_data_by_ticker={"A": a_prices, "B": b_prices})
    a_w = float(allocated.loc[allocated["ticker"] == "A", "weight"].iloc[0])
    b_w = float(allocated.loc[allocated["ticker"] == "B", "weight"].iloc[0])
    assert a_w > b_w


def test_portfolio_engine_v3_weight_sum_is_one() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "A", "strategy_type": "pead", "signal_date": "2026-03-24", "score": 2.0},
            {"ticker": "B", "strategy_type": "breakout", "signal_date": "2026-03-24", "score": 1.0},
            {"ticker": "C", "strategy_type": "breakout", "signal_date": "2026-03-24", "score": 1.0},
        ]
    )
    prices = pd.Series([100, 100.2, 100.3, 100.4, 100.35, 100.5, 100.45, 100.6, 100.55, 100.65])
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    allocated = engine.allocate_capital(df, price_data_by_ticker={"A": prices, "B": prices, "C": prices})
    assert abs(float(allocated["weight"].sum()) - 1.0) < 1e-12


def test_portfolio_engine_v3_fallback_without_volatility_data() -> None:
    df = pd.DataFrame(
        [
            {"ticker": "A", "strategy_type": "pead", "signal_date": "2026-03-24", "score": 2.0},
            {"ticker": "B", "strategy_type": "breakout", "signal_date": "2026-03-24", "score": 1.0},
        ]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0, "max_weight_per_position": 0.8})
    allocated = engine.allocate_capital(df, price_data_by_ticker={})  # volatility yok -> score-only
    a_w = float(allocated.loc[allocated["ticker"] == "A", "weight"].iloc[0])
    b_w = float(allocated.loc[allocated["ticker"] == "B", "weight"].iloc[0])
    assert abs(a_w - (2.0 / 3.0)) < 1e-12
    assert abs(b_w - (1.0 / 3.0)) < 1e-12
