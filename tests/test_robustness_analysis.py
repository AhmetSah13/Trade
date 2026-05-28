# -*- coding: utf-8 -*-
"""
Phase 5: Robustness and Regime Analysis testleri.
Sentetik veri ile parametre sağlamlığı, rejim sınıflandırma ve stabilite skoru doğrulanır.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.robustness_analysis import (
    detect_market_regimes,
    parameter_robustness_analysis,
    regime_performance_analysis,
    run_parameter_robustness_analysis,
    run_regime_performance_analysis,
    run_stability_scores,
    strategy_stability_metrics,
)


def test_parameter_robustness_empty() -> None:
    """Boş sweep DataFrame boş sonuç döndürür."""
    out = parameter_robustness_analysis(pd.DataFrame())
    assert out.empty


def test_parameter_robustness_calculation() -> None:
    """Parametre gruplarına göre mean_return, return_std, robustness_score hesaplanır."""
    sweep = pd.DataFrame([
        {"breakout_lookback": 20, "volume_spike_multiplier": 1.5, "cumulative_return": 0.10, "max_drawdown": -0.05, "win_rate": 0.55},
        {"breakout_lookback": 20, "volume_spike_multiplier": 1.5, "cumulative_return": 0.12, "max_drawdown": -0.06, "win_rate": 0.58},
        {"breakout_lookback": 50, "volume_spike_multiplier": 2.0, "cumulative_return": 0.08, "max_drawdown": -0.10, "win_rate": 0.52},
    ])
    out = parameter_robustness_analysis(sweep, param_columns=["breakout_lookback", "volume_spike_multiplier"])
    assert len(out) == 2
    assert "mean_return" in out.columns
    assert "return_std" in out.columns
    assert "robustness_score" in out.columns
    row20 = out[out["breakout_lookback"] == 20].iloc[0]
    assert row20["mean_return"] == pytest.approx(0.11)
    assert row20["n_observations"] == 2
    assert row20["robustness_score"] == pytest.approx(0.11 / (1 + row20["return_std"] + abs(row20["drawdown_std"])), rel=1e-5)


def test_parameter_robustness_run_writes_csv(tmp_path: Path) -> None:
    """run_parameter_robustness_analysis CSV yazar."""
    sweep_path = tmp_path / "parameter_sweep_results.csv"
    sweep = pd.DataFrame([
        {"breakout_lookback": 20, "cumulative_return": 0.05, "max_drawdown": -0.03, "win_rate": 0.5},
    ])
    sweep.to_csv(sweep_path, index=False)
    out = run_parameter_robustness_analysis(results_dir=tmp_path, sweep_file="parameter_sweep_results.csv", output_file="parameter_robustness.csv")
    assert not out.empty
    assert (tmp_path / "parameter_robustness.csv").exists()
    loaded = pd.read_csv(tmp_path / "parameter_robustness.csv")
    assert "experiment_id" in loaded.columns or "robustness_score" in loaded.columns
    assert "timestamp" in loaded.columns


def test_detect_market_regimes_empty() -> None:
    """Boş fiyat serisi boş DataFrame döndürür."""
    out = detect_market_regimes(pd.Series(dtype=float))
    assert out.empty or "regime_trend" in out.columns


def test_detect_market_regimes_trend_range() -> None:
    """Trend: fiyat > SMA, range: fiyat <= SMA."""
    # Yukarı trend (fiyatlar SMA'nın üstünde)
    prices = pd.Series([100.0, 101, 102, 103, 104] * 50, index=pd.date_range("2020-01-01", periods=250, freq="B"))
    out = detect_market_regimes(prices, sma_period=200)
    assert "date" in out.columns
    assert "regime_trend" in out.columns
    assert out["regime_trend"].isin(["trend", "range"]).all()
    # Başta yeterli veri yokken SMA = price olabilir
    assert len(out) == len(prices)


def test_detect_market_regimes_volatility_labels() -> None:
    """regime_volatility kolonu high_volatility / low_volatility içerir."""
    import numpy as np
    np.random.seed(42)
    n = 100
    prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
    series = pd.Series(prices, index=pd.date_range("2020-01-01", periods=n, freq="B"))
    out = detect_market_regimes(series, sma_period=50, vol_window=20)
    assert "regime_volatility" in out.columns
    uniq = out["regime_volatility"].dropna().unique()
    assert all(v in ("high_volatility", "low_volatility") or v is None for v in uniq)


def test_regime_performance_analysis_no_regime() -> None:
    """Rejim tablosu yoksa tek satır 'all' rejimi döner."""
    equity = pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "equity": [100.0, 101.0]})
    trades = pd.DataFrame({
        "entry_date": ["2020-01-01"],
        "exit_date": ["2020-01-05"],
        "return_pct": [0.01],
    })
    out = regime_performance_analysis(equity, trades, regime_df=None)
    assert len(out) == 1
    assert out.iloc[0]["regime"] == "all"
    assert out.iloc[0]["total_trades"] == 1
    assert out.iloc[0]["win_rate"] == 1.0
    assert "timestamp" in out.columns


def test_regime_performance_analysis_with_return_pct() -> None:
    """return_pct ile win_rate ve cumulative_return hesaplanır."""
    equity = pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "equity": [100.0, 102.0]})
    trades = pd.DataFrame({
        "entry_date": ["2020-01-01", "2020-01-02"],
        "exit_date": ["2020-01-02", "2020-01-03"],
        "return_pct": [0.02, -0.01],
    })
    out = regime_performance_analysis(equity, trades, regime_df=None)
    assert out.iloc[0]["total_trades"] == 2
    assert out.iloc[0]["win_rate"] == 0.5
    assert out.iloc[0]["average_trade_return"] == pytest.approx(0.005)
    cum = (1 + 0.02) * (1 - 0.01) - 1
    assert out.iloc[0]["cumulative_return"] == pytest.approx(cum, rel=1e-4)


def test_strategy_stability_metrics() -> None:
    """stability_score = cumulative_return / (1 + max_drawdown + equity_volatility)."""
    equity = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=10, freq="B"),
        "equity": [100.0, 101, 102, 101.5, 103, 102, 104, 103.5, 105, 106],
    })
    m = strategy_stability_metrics(equity)
    assert "cumulative_return" in m
    assert "max_drawdown" in m
    assert "equity_volatility" in m
    assert "stability_score" in m
    assert m["cumulative_return"] == pytest.approx(0.06, rel=1e-4)  # 106/100 - 1
    denom = 1.0 + abs(m["max_drawdown"]) + m["equity_volatility"]
    assert m["stability_score"] == pytest.approx(m["cumulative_return"] / denom, rel=1e-5)


def test_strategy_stability_empty() -> None:
    """Boş equity boş metrik değerleri döndürür."""
    m = strategy_stability_metrics(pd.DataFrame())
    assert m["stability_score"] == 0.0
    assert m["cumulative_return"] == 0.0


def test_run_stability_scores_writes_csv(tmp_path: Path) -> None:
    """run_stability_scores CSV yazar."""
    equity_path = tmp_path / "daily_equity_curve.csv"
    pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "equity": [100.0, 101.0]}).to_csv(equity_path, index=False)
    out = run_stability_scores(equity_path, results_dir=tmp_path, output_file="stability_scores.csv", experiment_id="exp1", strategy_name="test")
    assert not out.empty
    assert (tmp_path / "stability_scores.csv").exists()
    loaded = pd.read_csv(tmp_path / "stability_scores.csv")
    assert "experiment_id" in loaded.columns
    assert "strategy_name" in loaded.columns
    assert "stability_score" in loaded.columns
    assert "timestamp" in loaded.columns


def test_run_regime_analysis_writes_csv(tmp_path: Path) -> None:
    """run_regime_performance_analysis CSV yazar."""
    eq_path = tmp_path / "equity.csv"
    th_path = tmp_path / "trades.csv"
    pd.DataFrame({"date": ["2020-01-01", "2020-01-02"], "equity": [100.0, 101.0]}).to_csv(eq_path, index=False)
    pd.DataFrame({"entry_date": ["2020-01-01"], "exit_date": ["2020-01-05"], "return_pct": [0.01]}).to_csv(th_path, index=False)
    out = run_regime_performance_analysis(eq_path, th_path, results_dir=tmp_path, output_file="regime_analysis.csv")
    assert not out.empty
    assert (tmp_path / "regime_analysis.csv").exists()
    loaded = pd.read_csv(tmp_path / "regime_analysis.csv")
    assert "regime" in loaded.columns
    assert "total_trades" in loaded.columns
    assert "timestamp" in loaded.columns
