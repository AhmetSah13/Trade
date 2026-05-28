# -*- coding: utf-8 -*-
"""
Phase 10: Validation Framework testleri.

Skor kartı oluşturma, kural config yükleme, hard/soft kural sonuçları,
PASS/WATCHLIST/FAIL, eksik metrikte SKIP, promotion_registry append, rapor üretimi,
regime consistency score, runner kısmi girdi. Sentetik veri kullanılır.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.validation_framework import (
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_WATCHLIST,
    RULE_FAIL,
    RULE_PASS,
    RULE_SKIP,
    build_strategy_scorecard,
    evaluate_acceptance_rules,
    assign_validation_status,
    status_to_promotion_state,
    write_validation_outputs,
    load_validation_rules,
    load_validation_inputs,
    run_validation_framework,
)


def test_scorecard_building_from_minimal_inputs() -> None:
    """Minimal girdi ile skor kartı oluşturulur; eksik alanlar null."""
    inputs = {
        "parameter_sweep_results": pd.DataFrame([
            {"strategy_name": "s1", "total_trades": 100, "win_rate": 0.55, "cumulative_return": 0.15, "max_drawdown": -0.10},
        ]),
    }
    card = build_strategy_scorecard(inputs, strategy_name="s1")
    assert card["strategy_name"] == "s1"
    assert card["total_trades"] == 100
    assert card["win_rate"] == 0.55
    assert card["cumulative_return"] == 0.15
    assert card["max_drawdown"] == -0.10
    assert card["stability_score"] is None
    assert card["regime_consistency_score"] is None


def test_rules_config_loading(tmp_path: Path) -> None:
    """validation_rules.yaml yüklenir."""
    cfg = tmp_path / "validation_rules.yaml"
    cfg.write_text("validation_rules:\n  min_total_trades: 50\n  max_drawdown_abs: 0.20\n", encoding="utf-8")
    loaded = load_validation_rules(cfg)
    assert "validation_rules" in loaded
    assert loaded["validation_rules"]["min_total_trades"] == 50


def test_hard_rule_failure_produces_fail() -> None:
    """Zorunlu kural ihlali FAIL üretir."""
    scorecard = {"total_trades": 10, "cumulative_return": 0.20, "max_drawdown": -0.15}
    rules = {
        "validation_rules": {
            "min_total_trades": 50,
            "min_cumulative_return": 0.10,
            "max_drawdown_abs": 0.20,
        },
        "hard_rule_keys": ["min_total_trades", "min_cumulative_return", "max_drawdown_abs"],
    }
    results, status = evaluate_acceptance_rules(scorecard, rules)
    assert status == STATUS_FAIL
    rule_names = [r["rule_name"] for r in results if r["rule_result"] == RULE_FAIL]
    assert "min_total_trades" in rule_names


def test_soft_concern_produces_watchlist() -> None:
    """Sadece soft kural ihlali WATCHLIST üretir."""
    scorecard = {
        "total_trades": 100,
        "cumulative_return": 0.15,
        "max_drawdown": -0.10,
        "top_5_trade_contribution_share": 0.70,
    }
    rules = {
        "validation_rules": {
            "min_total_trades": 50,
            "max_drawdown_abs": 0.20,
            "max_top_5_trade_contribution_share": 0.50,
        },
        "hard_rule_keys": ["min_total_trades", "max_drawdown_abs"],
    }
    results, status = evaluate_acceptance_rules(scorecard, rules)
    assert status == STATUS_WATCHLIST
    assert any(r["rule_name"] == "max_top_5_trade_contribution_share" and r["rule_result"] == RULE_FAIL for r in results)


def test_all_passing_rules_produce_pass() -> None:
    """Tüm kurallar geçerse PASS."""
    scorecard = {
        "total_trades": 100,
        "cumulative_return": 0.15,
        "max_drawdown": -0.10,
        "after_costs_return": 0.12,
    }
    rules = {
        "validation_rules": {
            "min_total_trades": 50,
            "min_cumulative_return": 0.10,
            "max_drawdown_abs": 0.20,
            "require_positive_after_costs": True,
        },
        "hard_rule_keys": ["min_total_trades", "min_cumulative_return", "max_drawdown_abs", "require_positive_after_costs"],
    }
    results, status = evaluate_acceptance_rules(scorecard, rules)
    assert status == STATUS_PASS
    assert all(r["rule_result"] in (RULE_PASS, RULE_SKIP) for r in results)


def test_missing_optional_metrics_produce_skip() -> None:
    """Eksik opsiyonel metrikler SKIP üretir; çökme olmaz."""
    scorecard = {"strategy_name": "s1", "total_trades": 60}
    rules = {
        "validation_rules": {
            "min_total_trades": 50,
            "min_stability_score": 0.10,
            "min_walk_forward_pass_rate": 0.60,
        },
        "hard_rule_keys": ["min_total_trades"],
    }
    results, status = evaluate_acceptance_rules(scorecard, rules)
    assert status == STATUS_PASS
    skips = [r for r in results if r["rule_result"] == RULE_SKIP]
    assert any(r["rule_name"] == "min_stability_score" for r in skips)


def test_promotion_registry_appends(tmp_path: Path) -> None:
    """promotion_registry.csv append edilir."""
    scorecard = {"strategy_name": "s1", "validation_status": STATUS_PASS}
    rule_results = []
    write_validation_outputs(
        scorecard,
        rule_results,
        STATUS_PASS,
        tmp_path,
        strategy_name="s1",
        experiment_id="e1",
        write_report=False,
    )
    reg = pd.read_csv(tmp_path / "promotion_registry.csv")
    assert len(reg) == 1
    write_validation_outputs(
        scorecard,
        rule_results,
        STATUS_WATCHLIST,
        tmp_path,
        strategy_name="s1",
        experiment_id="e2",
        write_report=False,
    )
    reg2 = pd.read_csv(tmp_path / "promotion_registry.csv")
    assert len(reg2) == 2


def test_validation_report_generation(tmp_path: Path) -> None:
    """Rapor Markdown dosyası oluşturulur."""
    scorecard = {"strategy_name": "s1", "total_trades": 80, "cumulative_return": 0.12}
    rule_results = [
        {"rule_name": "min_total_trades", "threshold": 50, "actual_value": 80, "rule_result": RULE_PASS, "rule_notes": ""},
    ]
    write_validation_outputs(
        scorecard,
        rule_results,
        STATUS_PASS,
        tmp_path,
        strategy_name="s1",
        write_report=True,
    )
    report_dir = tmp_path / "validation_reports"
    assert report_dir.exists()
    reports = list(report_dir.glob("*.md"))
    assert len(reports) >= 1
    content = reports[0].read_text(encoding="utf-8")
    assert "PASS" in content
    assert "Skor" in content or "scorecard" in content.lower() or "Özet" in content


def test_regime_consistency_score_in_scorecard() -> None:
    """regime_analysis mevcutsa regime_consistency_score skor kartına eklenir."""
    regime_df = pd.DataFrame([
        {"regime_label": "trend", "cumulative_return": 0.10},
        {"regime_label": "range", "cumulative_return": 0.05},
    ])
    inputs = {"regime_analysis": regime_df}
    card = build_strategy_scorecard(inputs, strategy_name="default")
    assert card["regime_consistency_score"] is not None
    assert 0 <= card["regime_consistency_score"] <= 1.0


def test_run_validation_framework_partial_input_graceful(tmp_path: Path) -> None:
    """Girdi yok veya kısmi olsa bile runner çökmez."""
    out = tmp_path / "validation_out"
    summary = run_validation_framework(
        strategy_name="test",
        research_results_dir=tmp_path,
        output_dir=out,
        config_path=None,
        write_report=False,
    )
    assert "validation_status" in summary
    assert summary["validation_status"] in (STATUS_PASS, STATUS_WATCHLIST, STATUS_FAIL)
    if out.exists():
        if (out / "strategy_validation_scorecard.csv").exists():
            sc = pd.read_csv(out / "strategy_validation_scorecard.csv")
            assert "strategy_name" in sc.columns


def test_status_to_promotion_state() -> None:
    """PASS->CANDIDATE, WATCHLIST->WATCHLIST, FAIL->REJECTED."""
    assert status_to_promotion_state(STATUS_PASS) == "CANDIDATE"
    assert status_to_promotion_state(STATUS_WATCHLIST) == "WATCHLIST"
    assert status_to_promotion_state(STATUS_FAIL) == "REJECTED"


def test_assign_validation_status() -> None:
    """assign_validation_status kural listesinden durum çıkarır."""
    pass_results = [{"rule_name": "a", "rule_result": RULE_PASS}, {"rule_name": "b", "rule_result": RULE_PASS}]
    assert assign_validation_status(pass_results) == STATUS_PASS
    fail_hard = [{"rule_name": "min_total_trades", "rule_result": RULE_FAIL}, {"rule_name": "b", "rule_result": RULE_PASS}]
    assert assign_validation_status(fail_hard, hard_rule_keys=["min_total_trades"]) == STATUS_FAIL
