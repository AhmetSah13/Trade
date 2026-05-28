# -*- coding: utf-8 -*-
"""
Phase 4: Research Runner testleri.
Mantık ve şema doğrulanır; uzun simülasyonlar monkeypatch ile atlanır.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.research_runner import (
    DEFAULT_RESEARCH_OUTPUT_DIR,
    generate_parameter_grid,
    run_parameter_sweep,
    run_single_experiment,
    run_strategy_comparison,
    run_walk_forward_test,
)


def test_generate_parameter_grid() -> None:
    """generate_parameter_grid Kartezyen çarpım üretir."""
    grid = generate_parameter_grid({
        "breakout_lookback": [20, 50],
        "volume_spike_multiplier": [1.5, 2.0],
    })
    assert len(grid) == 4
    combos = {(g["breakout_lookback"], g["volume_spike_multiplier"]) for g in grid}
    assert combos == {(20, 1.5), (20, 2.0), (50, 1.5), (50, 2.0)}

    empty = generate_parameter_grid({})
    assert empty == [{}]

    single = generate_parameter_grid({"a": [1, 2, 3]})
    assert len(single) == 3
    assert [r["a"] for r in single] == [1, 2, 3]


def test_run_single_experiment_returns_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_single_experiment en azından experiment_id, timestamp ve metrik alanları döndürür."""
    def fake_runner(*, ticker_file: str, period: str, output_dir: Path, **kwargs: object) -> dict:
        return {
            "total_trades": 10,
            "win_rate": 0.6,
            "cumulative_return": 0.15,
            "max_drawdown": -0.08,
            "average_return_per_trade": 0.02,
            "utilization_ratio": 0.7,
            "excess_vs_spy": 0.05,
            "average_holding_duration_days": 12.0,
        }

    monkeypatch.setattr("src.research_runner.run_canonical_strategy", fake_runner)

    config = {
        "ticker_file": "data/tickers_nasdaq100.txt",
        "period": "3y",
        "breakout_lookback": 20,
        "volume_spike_multiplier": 1.5,
    }
    row = run_single_experiment(config, output_base_dir=tmp_path, experiment_runner=fake_runner)

    assert "experiment_id" in row
    assert "timestamp" in row
    assert "parameter_json" in row
    assert row["total_trades"] == 10
    assert row["win_rate"] == 0.6
    assert row["cumulative_return"] == 0.15
    assert row["max_drawdown"] == -0.08
    assert row["utilization_ratio"] == 0.7
    assert row["average_holding_days"] == 12.0


def test_parameter_sweep_runs_all_combinations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_parameter_sweep tüm parametre kombinasyonları için deney çalıştırır ve CSV yazar."""
    call_count = 0

    def fake_runner(*, ticker_file: str, period: str, output_dir: Path, **kwargs: object) -> dict:
        nonlocal call_count
        call_count += 1
        return {
            "total_trades": 1,
            "win_rate": 0.5,
            "cumulative_return": 0.0,
            "max_drawdown": -0.01,
            "average_return_per_trade": 0.0,
            "utilization_ratio": 0.2,
            "excess_vs_spy": 0.0,
            "average_holding_duration_days": 5.0,
        }

    param_grid = {"breakout_lookback": [10, 20], "volume_spike_multiplier": [1.5]}
    base = {"period": "1y", "ticker_file": "data/tickers_nasdaq100.txt"}
    df = run_parameter_sweep(param_grid, base_config=base, output_dir=tmp_path, experiment_runner=fake_runner)

    assert call_count == 2
    assert len(df) == 2
    assert (tmp_path / "parameter_sweep_results.csv").exists()
    loaded = pd.read_csv(tmp_path / "parameter_sweep_results.csv")
    assert "experiment_id" in loaded.columns
    assert "breakout_lookback" in loaded.columns
    assert "cumulative_return" in loaded.columns
    assert set(loaded["breakout_lookback"].astype(int)) == {10, 20}


def test_walk_forward_generates_multiple_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_walk_forward_test walk_forward_validation çağırır ve walk_forward_results.csv yazar."""
    def fake_wfv(*args: object, **kwargs: object) -> tuple:
        summary = pd.DataFrame([
            {
                "train_start": "2018-01-01",
                "train_end": "2020-12-31",
                "test_start": "2021-01-01",
                "test_end": "2021-12-31",
                "selected_breakout_lookback": 15,
                "selected_volume_spike_multiplier": 1.5,
                "test_total_trades": 8,
                "test_cumulative_return": 0.05,
                "test_max_drawdown": -0.03,
            },
        ])
        return summary, pd.DataFrame(), pd.DataFrame(), []

    monkeypatch.setattr("src.research_runner.run_walk_forward_validation", fake_wfv)

    df = run_walk_forward_test(
        ticker_file="data/tickers_nasdaq100.txt",
        period="5y",
        training_window_years=2,
        test_window_years=1,
        step_years=1,
        output_dir=tmp_path,
    )

    assert len(df) == 1
    assert (tmp_path / "walk_forward_results.csv").exists()
    loaded = pd.read_csv(tmp_path / "walk_forward_results.csv")
    assert "train_start" in loaded.columns or "test_start" in loaded.columns
    assert "best_parameters" in loaded.columns


def test_strategy_comparison_runs_multiple_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_strategy_comparison her strateji için bir deney çalıştırır ve CSV yazar."""
    def fake_runner(*, ticker_file: str, period: str, output_dir: Path, **kwargs: object) -> dict:
        return {
            "total_trades": 5,
            "win_rate": 0.5,
            "cumulative_return": 0.1,
            "max_drawdown": -0.05,
            "average_return_per_trade": 0.02,
            "utilization_ratio": 0.5,
            "excess_vs_spy": 0.02,
            "average_holding_duration_days": 10.0,
        }

    strategies = [
        {"strategy_name": "breakout_a", "breakout_lookback": 10, "period": "3y"},
        {"strategy_name": "breakout_b", "breakout_lookback": 20, "period": "3y"},
    ]
    df = run_strategy_comparison(strategies, output_dir=tmp_path, experiment_runner=fake_runner)

    assert len(df) == 2
    assert (tmp_path / "strategy_comparison_results.csv").exists()
    loaded = pd.read_csv(tmp_path / "strategy_comparison_results.csv")
    assert list(loaded["strategy_name"]) == ["breakout_a", "breakout_b"]
    assert "cumulative_return" in loaded.columns
