# -*- coding: utf-8 -*-
"""
Research Automation Engine testleri.
Parametre üretimi, skorlama, çıktı dosyaları ve (mock) deney kaydı doğrulanır.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.research_automation_engine import (
    load_search_space,
    generate_combinations,
    compute_raw_score,
    normalize_scores,
    run_research_automation,
    write_best_strategies_report,
)


def test_load_search_space(tmp_path: Path) -> None:
    """load_search_space YAML dosyasını yükler."""
    yaml_path = tmp_path / "search.yaml"
    yaml_path.write_text("""
strategies:
  s1:
    a: [1, 2]
    b: [10]
""", encoding="utf-8")
    space = load_search_space(yaml_path)
    assert "strategies" in space
    assert "s1" in space["strategies"]
    assert space["strategies"]["s1"]["a"] == [1, 2]
    assert space["strategies"]["s1"]["b"] == [10]

    assert load_search_space(tmp_path / "yok.yaml") == {}


def test_generate_combinations_grid() -> None:
    """grid_search modunda tüm kombinasyonlar üretilir."""
    space = {"strategies": {"s1": {"a": [1, 2], "b": [10, 20]}}}
    combos = generate_combinations(space, mode="grid_search")
    assert len(combos) == 4
    names = [c[0] for c in combos]
    assert all(n == "s1" for n in names)
    params = [c[1] for c in combos]
    assert {"a": 1, "b": 10} in params
    assert {"a": 2, "b": 20} in params


def test_generate_combinations_random() -> None:
    """random_search modunda en fazla max_experiments örnek döner."""
    space = {"strategies": {"s1": {"a": [1, 2, 3, 4, 5], "b": [10, 20]}}}
    combos = generate_combinations(space, mode="random_search", max_experiments=3)
    assert len(combos) == 3
    combos_all = generate_combinations(space, mode="random_search", max_experiments=1000)
    assert len(combos_all) == 10


def test_compute_raw_score() -> None:
    """Ham skor formülü: 0.4*cr + 0.3*stability + 0.2*robustness - 0.1*|dd|."""
    row = {
        "cumulative_return": 0.20,
        "stability_score": 0.5,
        "robustness_score": 0.3,
        "max_drawdown": -0.10,
    }
    s = compute_raw_score(row)
    assert abs(s - (0.4 * 0.2 + 0.3 * 0.5 + 0.2 * 0.3 - 0.1 * 0.1)) < 1e-6
    row2 = {"cumulative_return": None, "max_drawdown": None}
    s2 = compute_raw_score(row2)
    assert s2 == 0.0


def test_normalize_scores() -> None:
    """normalize_scores [0,1] min-max uygular."""
    ser = pd.Series([1.0, 2.0, 3.0])
    out = normalize_scores(ser)
    assert out.min() == 0.0
    assert out.max() == 1.0
    assert out.iloc[1] == pytest.approx(0.5)
    single = pd.Series([5.0])
    out_single = normalize_scores(single)
    assert out_single.iloc[0] == 1.0


def test_write_best_strategies_report(tmp_path: Path) -> None:
    """best_strategies_report.md oluşturulur ve içerik doğrudur."""
    df = pd.DataFrame([
        {"strategy_name": "s1", "experiment_id": "e1", "parameters": "{}", "cumulative_return": 0.1, "max_drawdown": -0.05, "stability_score": 0.2, "robustness_score": 0.3, "validation_status": "PASS", "final_score": 0.9},
        {"strategy_name": "s2", "experiment_id": "e2", "parameters": "{}", "cumulative_return": 0.05, "max_drawdown": -0.10, "stability_score": 0.1, "robustness_score": 0.1, "validation_status": "WATCHLIST", "final_score": 0.5},
    ])
    path = tmp_path / "best_strategies_report.md"
    write_best_strategies_report(df, path)
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "En İyi Stratejiler" in text
    assert "s1" in text and "e1" in text
    assert "PASS" in text


def test_run_research_automation_param_generation_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_research_automation parametre üretir, mock deney çalıştırır, CSV ve rapor yazar."""
    search_yaml = tmp_path / "search.yaml"
    search_yaml.write_text("""
strategies:
  breakout_volume:
    breakout_lookback: [15, 20]
    volume_spike_multiplier: [1.5]
""", encoding="utf-8")
    validation_yaml = tmp_path / "validation_rules.yaml"
    validation_yaml.write_text("""
validation_rules:
  min_total_trades: 10
  min_cumulative_return: 0.0
hard_rule_keys:
  - min_total_trades
  - min_cumulative_return
""", encoding="utf-8")

    def fake_runner(*, ticker_file: str, period: str, output_dir: Path, **kwargs: object) -> dict:
        return {
            "total_trades": 60,
            "win_rate": 0.55,
            "cumulative_return": 0.12,
            "max_drawdown": -0.08,
            "average_return_per_trade": 0.01,
            "utilization_ratio": 0.6,
        }

    monkeypatch.setattr("src.research_automation_engine.run_single_experiment", lambda cfg, **kw: {
        "experiment_id": f"exp_{hash(str(cfg)) % 10000}",
        "timestamp": "2025-01-01T00:00:00Z",
        "strategy_name": cfg.get("strategy_name", ""),
        "parameter_json": "{}",
        "breakout_lookback": cfg.get("breakout_lookback"),
        "volume_spike_multiplier": cfg.get("volume_spike_multiplier"),
        "total_trades": 60,
        "win_rate": 0.55,
        "cumulative_return": 0.12,
        "max_drawdown": -0.08,
        "average_trade_return": 0.01,
        "equity_final": None,
        "average_holding_days": None,
        "utilization_ratio": 0.6,
        "excess_vs_spy": None,
        "sharpe_like_ratio": None,
    })
    with patch("src.research_automation_engine.register_experiment", MagicMock(return_value="ok")):
        out_dir = tmp_path / "out"
        config = {
            "search_space_path": str(search_yaml),
            "mode": "grid_search",
            "output_dir": str(out_dir),
            "validation_rules_path": str(validation_yaml),
        }
        result = run_research_automation(config)

    assert not result.empty
    assert len(result) == 2
    assert "experiment_id" in result.columns
    assert "strategy_name" in result.columns
    assert "parameters" in result.columns
    assert "cumulative_return" in result.columns
    assert "max_drawdown" in result.columns
    assert "stability_score" in result.columns
    assert "robustness_score" in result.columns
    assert "validation_status" in result.columns
    assert "final_score" in result.columns
    for col in ["experiment_id", "strategy_name", "parameters", "cumulative_return", "max_drawdown",
                "stability_score", "robustness_score", "validation_status", "final_score"]:
        assert col in result.columns

    csv_path = out_dir / "strategy_discovery_results.csv"
    assert csv_path.exists()
    report_path = out_dir / "best_strategies_report.md"
    assert report_path.exists()


def test_run_research_automation_registers_experiments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Her deney için register_experiment çağrılır."""
    search_yaml = tmp_path / "search.yaml"
    search_yaml.write_text("""
strategies:
  s1:
    a: [1]
""", encoding="utf-8")
    validation_yaml = tmp_path / "validation_rules.yaml"
    validation_yaml.write_text("validation_rules: {}\nhard_rule_keys: []", encoding="utf-8")

    rows_called = []

    def capture_single(config: dict, **kwargs: dict) -> dict:
        eid = f"e_{len(rows_called)}"
        rows_called.append({"experiment_id": eid, "strategy_name": config.get("strategy_name", "")})
        return {
            "experiment_id": eid,
            "timestamp": "2025-01-01T00:00:00Z",
            "strategy_name": config.get("strategy_name", ""),
            "parameter_json": "{}",
            "a": config.get("a"),
            "total_trades": 50,
            "win_rate": 0.5,
            "cumulative_return": 0.1,
            "max_drawdown": -0.05,
            "average_trade_return": 0.0,
            "equity_final": None,
            "average_holding_days": None,
            "utilization_ratio": None,
            "excess_vs_spy": None,
            "sharpe_like_ratio": None,
        }

    register_calls = []
    def capture_register(*args, **kwargs):  # noqa: E306
        register_calls.append({"args": args, "kwargs": kwargs})
        return kwargs.get("experiment_id") or "registered"

    monkeypatch.setattr("src.research_automation_engine.run_single_experiment", capture_single)
    monkeypatch.setattr("src.research_automation_engine.register_experiment", capture_register)

    out_dir = tmp_path / "out"
    run_research_automation({
        "search_space_path": str(search_yaml),
        "mode": "grid_search",
        "output_dir": str(out_dir),
        "validation_rules_path": str(validation_yaml),
    })

    assert len(register_calls) == 1
    assert register_calls[0]["kwargs"].get("strategy_name") == "s1"
    assert "experiment_id" in register_calls[0]["kwargs"]
