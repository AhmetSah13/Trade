# -*- coding: utf-8 -*-
"""
Phase 8: Multi-Strategy Portfolio Layer testleri.

Kapsar: strategies.yaml yükleme, birleşik sinyal üretimi, strategy_name taşınması,
strateji sermaye tahsisi, portfolio state strateji attribution, strategy_equity_curve,
diagnostics strategy_attribution. Sentetik veri kullanılır; gerçek piyasa verisi gerekmez.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import pytest

from src.diagnostics_analysis import strategy_attribution_analysis
from src.execution_simulator import build_execution_log
from src.multi_strategy_runner import (
    load_strategies_config,
    normalize_allocation_weights,
    run_multi_strategy_signals,
)
from src.portfolio_engine import (
    build_portfolio_state_from_snapshot,
    build_position_pnl_snapshot,
    load_portfolio_inputs,
    run_portfolio_engine,
    write_portfolio_outputs,
)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# -----------------------------------------------------------------------------
# 1) strategies.yaml yükleme
# -----------------------------------------------------------------------------


def test_load_strategies_config_missing_returns_empty(tmp_path: Path) -> None:
    """Config dosyası yoksa boş dict döner."""
    cfg = load_strategies_config(tmp_path / "yok.yaml")
    assert cfg == {}


def test_load_strategies_config_valid(tmp_path: Path) -> None:
    """Geçerli strategies.yaml okunur ve strategies anahtarı döner."""
    yaml_path = tmp_path / "strategies.yaml"
    yaml_path.write_text(
        "strategies:\n"
        "  s1:\n"
        "    ticker_file: data/t1.txt\n"
        "    allocation_weight: 0.5\n"
        "  s2:\n"
        "    ticker_file: data/t2.txt\n"
        "    allocation_weight: 0.5\n",
        encoding="utf-8",
    )
    cfg = load_strategies_config(yaml_path)
    assert "strategies" in cfg
    assert "s1" in cfg["strategies"] and "s2" in cfg["strategies"]
    assert cfg["strategies"]["s1"]["allocation_weight"] == 0.5


def test_normalize_allocation_weights_sum_one() -> None:
    """allocation_weight toplamı 1.0 olacak şekilde normalize edilir."""
    strategies = {
        "a": {"allocation_weight": 0.4},
        "b": {"allocation_weight": 0.6},
    }
    out = normalize_allocation_weights(strategies)
    assert abs(out["a"]["allocation_weight"] + out["b"]["allocation_weight"] - 1.0) < 1e-9


def test_normalize_allocation_weights_unequal_split() -> None:
    """Toplam 1 değilse normalize edilir."""
    strategies = {
        "x": {"allocation_weight": 1.0},
        "y": {"allocation_weight": 1.0},
    }
    out = normalize_allocation_weights(strategies)
    assert abs(out["x"]["allocation_weight"] - 0.5) < 1e-9
    assert abs(out["y"]["allocation_weight"] - 0.5) < 1e-9


# -----------------------------------------------------------------------------
# 2) Birleşik sinyal üretimi (mock ile)
# -----------------------------------------------------------------------------


def test_run_multi_strategy_signals_attaches_strategy_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """run_multi_strategy_signals her strateji için sinyal üretir ve strategy_name ekler."""
    config_path = tmp_path / "strategies.yaml"
    config_path.write_text(
        "strategies:\n"
        "  breakout:\n"
        "    ticker_file: data/t.txt\n"
        "    allocation_weight: 1.0\n",
        encoding="utf-8",
    )
    sentinel = pd.DataFrame([
        {"ticker": "AAPL", "signal_date": "2026-03-01", "ranking_score": 0.9},
    ])

    def fake_generate(_cfg, as_of_date=None, period=None):
        return sentinel.copy()

    from src import multi_strategy_runner
    monkeypatch.setattr(multi_strategy_runner, "generate_signals_dataframe", fake_generate)
    out_path = tmp_path / "signals.csv"
    combined = run_multi_strategy_signals(
        strategies_path=config_path,
        output_csv=out_path,
    )
    assert not combined.empty
    assert "strategy_name" in combined.columns
    assert combined["strategy_name"].iloc[0] == "breakout"
    assert out_path.exists()
    loaded = pd.read_csv(out_path)
    assert "strategy_name" in loaded.columns


def test_run_multi_strategy_signals_combined_dataframe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """İki strateji için iki ayrı DataFrame birleştirilir."""
    config_path = tmp_path / "strategies.yaml"
    config_path.write_text(
        "strategies:\n"
        "  s1:\n"
        "    ticker_file: data/t1.txt\n"
        "    allocation_weight: 0.5\n"
        "  s2:\n"
        "    ticker_file: data/t2.txt\n"
        "    allocation_weight: 0.5\n",
        encoding="utf-8",
    )
    def fake_generate(cfg, as_of_date=None, period=None):
        name = "s1" if "t1" in str(cfg.get("ticker_file", "")) else "s2"
        return _one_signal(cfg, name)

    from src import multi_strategy_runner
    monkeypatch.setattr(multi_strategy_runner, "generate_signals_dataframe", fake_generate)
    combined = run_multi_strategy_signals(strategies_path=config_path, output_csv=tmp_path / "out.csv")
    assert "strategy_name" in combined.columns
    assert set(combined["strategy_name"].unique()) == {"s1", "s2"}


def _one_signal(cfg: Dict, name: str) -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "TICK", "signal_date": "2026-03-01", "ranking_score": 0.8, "strategy_name": name},
    ])


# -----------------------------------------------------------------------------
# 3) strategy_name execution'a taşınması
# -----------------------------------------------------------------------------


def test_build_execution_log_preserves_strategy_name() -> None:
    """build_execution_log giriş satırlarındaki strategy_name çıktıda korunur."""
    approved = pd.DataFrame([
        {
            "ticker": "AAPL",
            "signal_date": "2026-03-01",
            "strategy_name": "breakout_volume",
            "execution_status": "FILLED",
            "raw_fill_price": 150.0,
            "effective_fill_price": 150.0,
            "filled_shares": 100.0,
            "commission_cost": 1.0,
            "notional": 15000.0,
        },
    ])
    log = build_execution_log(approved)
    assert not log.empty
    assert "strategy_name" in log.columns
    assert log["strategy_name"].iloc[0] == "breakout_volume"


# -----------------------------------------------------------------------------
# 4) Strateji sermaye tahsisi
# -----------------------------------------------------------------------------


def test_build_position_pnl_snapshot_uses_strategy_capital() -> None:
    """strategy_weights verildiğinde her pozisyon kendi strateji sermayesi ile boyutlanır."""
    open_df = pd.DataFrame([
        {"ticker": "AAPL", "entry_price": 100.0, "position_weight": 0.2, "strategy_name": "s1"},
        {"ticker": "MSFT", "entry_price": 200.0, "position_weight": 0.2, "strategy_name": "s2"},
    ])
    price_data = {}
    for t, p in [("AAPL", 100.0), ("MSFT", 200.0)]:
        price_data[t] = pd.DataFrame({"Close": [p]}, index=pd.DatetimeIndex([pd.Timestamp("2026-03-01")]))
    weights = {"s1": 0.6, "s2": 0.4}
    snapshot = build_position_pnl_snapshot(
        open_positions=open_df,
        price_data_by_ticker=price_data,
        as_of_date=pd.Timestamp("2026-03-01"),
        initial_capital=100_000.0,
        max_positions=5,
        strategy_weights=weights,
    )
    assert "strategy_name" in snapshot.columns
    assert set(snapshot["strategy_name"]) == {"s1", "s2"}
    s1_row = snapshot[snapshot["strategy_name"] == "s1"].iloc[0]
    s2_row = snapshot[snapshot["strategy_name"] == "s2"].iloc[0]
    assert s1_row["cost"] == 12_000.0
    assert s2_row["cost"] == 8_000.0


# -----------------------------------------------------------------------------
# 5) Portfolio state strateji attribution
# -----------------------------------------------------------------------------


def test_build_portfolio_state_from_snapshot_strategy_columns() -> None:
    """Snapshot'ta strategy_name varsa state'e strateji bazlı kolonlar yazılır."""
    snapshot = pd.DataFrame([
        {"ticker": "AAPL", "entry_price": 100.0, "shares": 100.0, "cost": 10_000.0, "market_value": 10_500.0, "unrealized_pnl": 500.0, "strategy_name": "s1"},
        {"ticker": "MSFT", "entry_price": 200.0, "shares": 50.0, "cost": 10_000.0, "market_value": 10_000.0, "unrealized_pnl": 0.0, "strategy_name": "s2"},
    ])
    hist_df = pd.DataFrame(columns=["ticker", "entry_date", "exit_date"])
    state, equity_row, strategy_equity_rows = build_portfolio_state_from_snapshot(
        snapshot, initial_capital=100_000.0, trade_history=hist_df
    )
    assert strategy_equity_rows
    assert any("s1" in str(r.get("strategy_name")) for r in strategy_equity_rows)
    assert any("s2" in str(r.get("strategy_name")) for r in strategy_equity_rows)
    assert "strategy_s1_invested" in state or any("strategy_" in k for k in state.keys())


# -----------------------------------------------------------------------------
# 6) strategy_equity_curve üretimi
# -----------------------------------------------------------------------------


def test_write_portfolio_outputs_strategy_equity_curve(tmp_path: Path) -> None:
    """write_portfolio_outputs strategy_equity_rows verilirse strategy_equity_curve.csv yazar."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    strategy_equity_rows = [
        {"date": "2026-03-01", "strategy_name": "s1", "equity": 40_000.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0},
        {"date": "2026-03-01", "strategy_name": "s2", "equity": 30_000.0, "realized_pnl": 0.0, "unrealized_pnl": 0.0},
    ]
    equity_row = {"date": "2026-03-01", "equity": 100_000.0, "cash": 0.0, "invested": 70_000.0}
    write_portfolio_outputs(
        state_dir=state_dir,
        portfolio_state={"total_equity": 100_000.0},
        equity_row=equity_row,
        position_snapshot=pd.DataFrame(),
        strategy_equity_rows=strategy_equity_rows,
    )
    curve_path = state_dir / "strategy_equity_curve.csv"
    assert curve_path.exists()
    df = pd.read_csv(curve_path)
    assert "strategy_name" in df.columns and "equity" in df.columns
    assert len(df) >= 2


# -----------------------------------------------------------------------------
# 7) Diagnostics strategy_attribution
# -----------------------------------------------------------------------------


def test_strategy_attribution_analysis_from_trades() -> None:
    """trade_df strategy_name içeriyorsa strateji bazlı metrikler üretilir."""
    trade_df = pd.DataFrame([
        {"ticker": "A", "strategy_name": "s1", "realized_return": 0.10},
        {"ticker": "B", "strategy_name": "s1", "realized_return": -0.05},
        {"ticker": "C", "strategy_name": "s2", "realized_return": 0.02},
    ])
    out = strategy_attribution_analysis(trade_df, strategy_weights={"s1": 0.5, "s2": 0.5})
    assert not out.empty
    assert "strategy_name" in out.columns
    assert "total_trades" in out.columns
    assert "win_rate" in out.columns
    assert "cumulative_return" in out.columns
    assert set(out["strategy_name"]) == {"s1", "s2"}
    s1 = out[out["strategy_name"] == "s1"].iloc[0]
    assert s1["total_trades"] == 2
    assert s1["win_rate"] == 0.5


def test_strategy_attribution_analysis_from_execution_log() -> None:
    """Sadece execution_log verildiğinde FILLED sayısı ve notional payı ile satır üretilir."""
    exec_df = pd.DataFrame([
        {"ticker": "A", "strategy_name": "s1", "execution_status": "FILLED", "notional": 10_000.0, "filled_shares": 100.0, "effective_fill_price": 100.0},
        {"ticker": "B", "strategy_name": "s2", "execution_status": "FILLED", "notional": 5_000.0, "filled_shares": 50.0, "effective_fill_price": 100.0},
    ])
    out = strategy_attribution_analysis(pd.DataFrame(), execution_log=exec_df)
    assert not out.empty
    assert set(out["strategy_name"]) == {"s1", "s2"}
    assert out["total_trades"].sum() == 2
    assert "contribution_to_portfolio_return" in out.columns


# -----------------------------------------------------------------------------
# 8) open_positions strategy_name enrichment (portfolio_engine)
# -----------------------------------------------------------------------------


def test_run_portfolio_engine_enriches_open_positions_from_execution(tmp_path: Path) -> None:
    """open_positions'ta strategy_name yoksa execution_log FILLED'dan doldurulur."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame([
        {"ticker": "AAPL", "entry_price": 100.0, "position_weight": 0.2},
    ]))
    _write_csv(state_dir / "execution_log.csv", pd.DataFrame([
        {
            "ticker": "AAPL",
            "execution_status": "FILLED",
            "strategy_name": "breakout_volume",
            "notional": 10_000.0,
            "filled_shares": 100.0,
            "effective_fill_price": 100.0,
        },
    ]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker", "entry_date", "exit_date"]))
    def fake_fetch(tickers, period=None):
        return {
            t: pd.DataFrame({"Close": [100.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-03-01")]))
            for t in tickers
        }
    run_portfolio_engine(
        state_dir=state_dir,
        initial_capital=100_000.0,
        max_positions=5,
        as_of_date="2026-03-01",
        strategy_weights={"breakout_volume": 1.0},
        fetch_mark_prices=fake_fetch,
    )
    snapshot_path = state_dir / "position_pnl_snapshot.csv"
    assert snapshot_path.exists()
    snap = pd.read_csv(snapshot_path)
    assert "strategy_name" in snap.columns and not snap.empty
    assert snap["strategy_name"].iloc[0] == "breakout_volume"
