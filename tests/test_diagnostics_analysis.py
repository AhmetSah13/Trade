# -*- coding: utf-8 -*-
"""
Phase 7: Advanced Diagnostics & Attribution testleri.
Trade katkı sıralaması, drawdown bölümü, performans dağılımı, aykırı bağımlılık ve runner.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.diagnostics_analysis import (
    drawdown_episode_analysis,
    outlier_dependency_analysis,
    performance_breakdown_analysis,
    run_full_diagnostics,
    trade_contribution_analysis,
)


def test_trade_contribution_ranking_logic() -> None:
    """Katkı sıralaması en yüksek getiriden en düşüğe; contribution_sign positive/negative."""
    df = pd.DataFrame({
        "ticker": ["A", "B", "C"],
        "entry_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "exit_date": ["2024-01-10", "2024-01-12", "2024-01-05"],
        "realized_return": [0.10, -0.05, 0.03],
        "holding_days": [9, 10, 2],
        "exit_reason": ["time", "stop", "time"],
    })
    out, summary = trade_contribution_analysis(df)
    assert len(out) == 3
    assert out["contribution_rank"].iloc[0] == 1
    assert out["contribution_sign"].iloc[0] == "positive"
    assert out["realized_return"].iloc[0] == pytest.approx(0.10)
    assert out["contribution_sign"].iloc[2] == "negative"
    assert summary["top_5_trade_contribution_share"] > 0
    assert summary["top_10_trade_contribution_share"] == pytest.approx(1.0)


def test_trade_contribution_empty() -> None:
    out, summary = trade_contribution_analysis(pd.DataFrame())
    assert out.empty
    assert summary["top_5_trade_contribution_share"] == 0.0


def test_drawdown_episode_detection() -> None:
    """Zirve → dip → toparlanma bölümü tespit edilir."""
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"]),
        "equity": [100.0, 105.0, 95.0, 90.0, 98.0, 106.0],
    })
    episodes, summary = drawdown_episode_analysis(df, min_drawdown_pct=0.01)
    assert len(episodes) >= 1
    assert "peak_date" in episodes.columns
    assert "trough_date" in episodes.columns
    assert "drawdown_pct" in episodes.columns
    assert episodes["drawdown_pct"].iloc[0] < 0
    assert "recovered_flag" in episodes.columns
    assert "max_drawdown_episode_depth" in summary


def test_drawdown_episode_empty_equity() -> None:
    episodes, summary = drawdown_episode_analysis(pd.DataFrame())
    assert episodes.empty
    assert summary["unrecovered_drawdown_count"] == 0


def test_performance_breakdown_by_ticker() -> None:
    df = pd.DataFrame({
        "ticker": ["A", "A", "B", "B"],
        "realized_return": [0.02, -0.01, 0.03, 0.01],
        "exit_reason": ["time", "stop", "time", "time"],
        "holding_days": [5, 3, 10, 8],
    })
    out = performance_breakdown_analysis(df)
    assert not out.empty
    ticker_breakdown = out[out["breakdown_type"] == "ticker"]
    assert len(ticker_breakdown) == 2
    assert set(ticker_breakdown["breakdown_value"]) == {"A", "B"}
    assert "total_trades" in out.columns
    assert "win_rate" in out.columns
    assert "cumulative_return" in out.columns


def test_performance_breakdown_by_exit_reason() -> None:
    df = pd.DataFrame({
        "ticker": ["A", "B"],
        "realized_return": [0.01, -0.02],
        "exit_reason": ["time_exit", "stop_loss"],
        "holding_days": [10, 2],
    })
    out = performance_breakdown_analysis(df)
    exit_breakdown = out[out["breakdown_type"] == "exit_reason"]
    assert len(exit_breakdown) == 2
    assert "time_exit" in exit_breakdown["breakdown_value"].tolist()
    assert "stop_loss" in exit_breakdown["breakdown_value"].tolist()


def test_performance_breakdown_holding_day_bucket() -> None:
    df = pd.DataFrame({
        "ticker": ["A", "B", "C"],
        "realized_return": [0.01, 0.02, 0.01],
        "holding_days": [2, 5, 20],
        "exit_reason": ["time", "time", "time"],
    })
    out = performance_breakdown_analysis(df)
    bucket_breakdown = out[out["breakdown_type"] == "holding_days_bucket"]
    assert not bucket_breakdown.empty
    values = bucket_breakdown["breakdown_value"].tolist()
    assert any("1-3" in str(v) for v in values)
    assert any("4-7" in str(v) or "15+" in str(v) for v in values)


def test_outlier_dependency_calculations() -> None:
    df = pd.DataFrame({
        "ticker": [f"T{i}" for i in range(10)],
        "realized_return": [0.50, 0.10, 0.08, 0.05, 0.04, 0.02, 0.01, 0.00, -0.01, -0.02],
    })
    out, summary = outlier_dependency_analysis(df)
    assert len(out) == 1
    row = out.iloc[0]
    assert "top_1_share" in out.columns
    assert "top_5_share" in out.columns
    assert "return_excluding_top_1" in out.columns
    assert "concentration_ratio" in out.columns
    assert row["top_5_share"] >= row["top_1_share"]
    assert summary.get("total_cumulative_return") is not None


def test_outlier_dependency_single_trade() -> None:
    df = pd.DataFrame({"ticker": ["A"], "realized_return": [0.10]})
    out, _ = outlier_dependency_analysis(df)
    assert out.empty or "top_1_share" in out.columns


def test_run_full_diagnostics_handles_missing_files_gracefully(tmp_path: Path) -> None:
    """Eksik trade_history ve equity dosyalarında çökmez; notes ile döner."""
    summary = run_full_diagnostics(
        trade_history_path=tmp_path / "nonexistent_trades.csv",
        daily_equity_curve_path=tmp_path / "nonexistent_equity.csv",
        results_dir=tmp_path,
    )
    assert "notes" in summary
    assert "trade_contributions_written" in summary
    assert summary["trade_contributions_written"] is False
    assert summary["drawdown_episodes_written"] is False


def test_run_full_diagnostics_writes_outputs_when_data_present(tmp_path: Path) -> None:
    trade_path = tmp_path / "trade_history.csv"
    equity_path = tmp_path / "daily_equity_curve.csv"
    pd.DataFrame({
        "ticker": ["A", "B"],
        "entry_date": ["2024-01-01", "2024-01-02"],
        "exit_date": ["2024-01-10", "2024-01-12"],
        "realized_return": [0.05, -0.02],
        "holding_days": [9, 10],
        "exit_reason": ["time", "stop"],
    }).to_csv(trade_path, index=False)
    pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "equity": [100.0, 98.0, 102.0],
    }).to_csv(equity_path, index=False)

    summary = run_full_diagnostics(
        trade_history_path=trade_path,
        daily_equity_curve_path=equity_path,
        results_dir=tmp_path,
    )
    assert summary["trade_contributions_written"] is True
    assert (tmp_path / "trade_contributions.csv").exists()
    assert (tmp_path / "performance_breakdowns.csv").exists()
    assert (tmp_path / "outlier_dependency.csv").exists()
    assert (tmp_path / "diagnostics_summary.csv").exists()
    if summary.get("drawdown_episodes_written"):
        assert (tmp_path / "drawdown_episodes.csv").exists()
